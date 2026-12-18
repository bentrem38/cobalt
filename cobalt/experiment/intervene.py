"""
intervene.py - the hand-edit test: does changing one stored setting by hand change the
assistant's response on that property, and only that property?

This is what an explicit, named memory makes possible: a person can read a setting,
decide it is wrong, and fix it. The test checks that the fix reaches the response.

A. Flip test (new responses)
   Turns are sampled from the evaluation timelines, per task. Each starts from COBALT's
   correct settings for that turn (the "before" prompt). Then, one concept at a time,
   the setting is changed by hand: a set value is flipped to its opposite (short to
   detailed), and an unset concept is given a value. Each edit gets its own response.
       success      the edited response follows the new value
       before       the before-edit response already showed that value (the model's own habit)
       effect       success minus before: how much the edit itself moved the response
       preserved    of the OTHER settings the before-edit response followed, the share the
                    edited response still follows (1.0 means the edit changed nothing else)

B. Repair test (no new responses; read from the step 6 outputs)
   On turns where a trained reader filed a wrong setting, compares the response given the
   reader's settings with the response given the corrected settings, both scored against
   the correct settings. This is what fixing the reader's mistakes by hand would gain.

Before-edit prompts are the same as COBALT-with-correct-settings in step 6, so those
responses are reused from outputs/experiment/ when present.

Run from the repository root, with your Ollama server running:
    python -m cobalt.experiment.intervene --per-task 3     # quick check
    python -m cobalt.experiment.intervene                  # 40 turns per task

Writes outputs/intervention/edits.jsonl, scores.json and summary.md
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from cobalt.assistant.llm import JUDGE_MAX_TOKENS, OllamaClient, OllamaError, model_present
from cobalt.assistant.prompt import build_messages
from cobalt.experiment.run import DEFAULT_OUT as EXPERIMENT_OUT, JUDGED, prompt_key, read_cache
from cobalt.experiment.score import THRESHOLDS, follows, load_thresholds
from cobalt.runs import mean_sd
from cobalt.schema import CONCEPT_TASKS, CONCEPTS, REPO, TASKS, UNSPEC
from cobalt.settings.evaluate import load_timelines

import checkers  # noqa: E402

DEFAULT_OUT = REPO / "outputs" / "intervention"
# Each named concept has two values, so an edit flips to the other one (short <-> detailed)
OPPOSITE = {c: {a: b, b: a} for c, (a, b) in CONCEPTS.items()}


def sample_turns(timelines, per_task, seed):
    """Distinct (task, message, settings) turns, up to per_task for each task."""
    seen, pool = set(), defaultdict(list)
    for tl in timelines:
        for t in tl["turns"]:
            sig = (t["task"], t["user_message"], json.dumps(t["gold_active"], sort_keys=True))
            if sig not in seen:
                seen.add(sig)
                pool[t["task"]].append(t)
    rng = random.Random(seed)
    return [t for task in TASKS for t in rng.sample(pool[task], min(per_task, len(pool[task])))]


def make_edits(turn, rng):
    """One edit per concept that applies to this task."""
    edits = []
    for c in CONCEPTS:
        if turn["task"] not in CONCEPT_TASKS[c]:
            continue
        old = turn["gold_active"][c]
        new = OPPOSITE[c][old] if old != UNSPEC else rng.choice(CONCEPTS[c])
        edits.append({"concept": c, "old": old, "new": new})
    return edits


class Generator:
    """Generates and judges responses, reusing step 6's caches and keeping its own."""

    def __init__(self, assistant, judge, out, experiment_out):
        """Loads step 6's caches first, so before-edit prompts are not generated again."""
        self.assistant, self.judge = assistant, judge
        self.resp_path, self.judge_path = out / "responses.jsonl", out / "judgments.jsonl"
        self.responses = {**read_cache(experiment_out / "responses.jsonl"), **read_cache(self.resp_path)}
        self.judgments = {**read_cache(experiment_out / "judgments.jsonl"), **read_cache(self.judge_path)}
        self.new = 0

    def response(self, settings, message):
        """(cache key, response text) for these settings and message, generating if new."""
        messages = build_messages(settings, message)
        key = prompt_key([self.assistant.model] + messages)
        if key not in self.responses:
            text = self.assistant.chat(messages)
            rec = {"key": key, "model": self.assistant.model, "system": messages[0]["content"],
                   "user": message, "response": text}
            with open(self.resp_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self.responses[key] = rec
            self.new += 1
        return key, self.responses[key]["response"]

    def judged(self, key, message, response):
        """The judge's parsed answer for a response, asking the judge only if not cached."""
        if key not in self.judgments:
            raw = self.judge.chat([{"role": "user", "content": checkers.judge_prompt(message, response)}])
            rec = {"key": key, "model": self.judge.model, "raw": raw, "parsed": checkers.parse_judge(raw)}
            with open(self.judge_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self.judgments[key] = rec
        return self.judgments[key]["parsed"]


def flip_test(turns, gen, thresholds, seed):
    """Runs every edit of every sampled turn and records, per edit: whether the edited
    response follows the new value (success), whether the unedited one already did
    (before), and which other settings stayed followed (others_kept).
    """
    rng = random.Random(seed)
    records = []
    for i, t in enumerate(turns, 1):
        msg, task, base = t["user_message"], t["task"], t["gold_active"]
        bkey, bresp = gen.response(base, msg)

        def check(concept, value, key, resp):
            # the judge is only asked when the check needs it (tone or editing behaviour)
            judged = gen.judged(key, msg, resp) if concept in JUDGED else None
            return follows(concept, value, resp, task, judged, thresholds)

        for e in make_edits(t, rng):
            edited = {**base, e["concept"]: e["new"]}
            ekey, eresp = gen.response(edited, msg)
            # Preservation is measured only on settings the before-edit response actually
            # followed; a setting it already ignored can't be "broken" by the edit
            others = {}
            for c, v in base.items():
                if c != e["concept"] and v != UNSPEC and check(c, v, bkey, bresp):
                    others[c] = check(c, v, ekey, eresp)
            records.append({**e, "task": task, "user_message": msg,
                            "success": check(e["concept"], e["new"], ekey, eresp),
                            "before": check(e["concept"], e["new"], bkey, bresp),
                            "others_kept": others, "base_key": bkey, "edit_key": ekey})
        print(f"  turn {i}/{len(turns)} ({task}): {gen.new} new responses so far")
    return records


def summarize_flips(records):
    """success, before, effect (success minus before) and preserved, over all edits,
    per concept and per concept=value. Edits the judge couldn't decide are left out.
    """
    groups = defaultdict(list)
    for r in records:
        groups["all"].append(r)
        groups[r["concept"]].append(r)
        groups[f"{r['concept']}={r['new']}"].append(r)
    out = {}
    for name, rs in groups.items():
        ok = [r for r in rs if r["success"] is not None and r["before"] is not None]
        kept = [v for r in rs for v in r["others_kept"].values() if v is not None]
        if not ok:
            continue
        success = sum(r["success"] for r in ok) / len(ok)
        before = sum(r["before"] for r in ok) / len(ok)
        out[name] = {"edits": len(ok), "success": round(success, 4), "before": round(before, 4),
                     "effect": round(success - before, 4),
                     "preserved": round(sum(kept) / len(kept), 4) if kept else None}
    return out


def repair_test(thresholds, experiment_out):
    """Reader-misread turns: reader-settings response vs corrected-settings response."""
    path = experiment_out / "turns.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    responses = read_cache(experiment_out / "responses.jsonl")
    judgments = read_cache(experiment_out / "judgments.jsonl")
    gold = {(r["timeline_id"], r["turn"]): r for r in rows if r["condition"] == "cobalt_gold"}
    results = {}
    for run in sorted({r["condition"] for r in rows if r["condition"].startswith("cobalt_reader:")}):
        c = defaultdict(int)
        for r in rows:
            if r["condition"] != run or r["given"] == r["gold_active"]:
                continue
            g = gold[(r["timeline_id"], r["turn"])]
            c["turns"] += 1
            for concept, want in r["gold_active"].items():
                if want == UNSPEC:
                    continue
                for name, row in (("misread", r), ("corrected", g)):
                    resp = responses[row["key"]]["response"]
                    ok = follows(concept, want, resp, row["task"], judgments.get(row["key"], {}).get("parsed"),
                                 thresholds)
                    if ok is not None:
                        c[f"{name}_total"] += 1
                        c[f"{name}_hit"] += ok
        if c["turns"]:
            results[run.split(":", 1)[1]] = {
                "turns_with_a_misread": c["turns"],
                "FVS_misread": round(c["misread_hit"] / max(c["misread_total"], 1), 4),
                "FVS_corrected": round(c["corrected_hit"] / max(c["corrected_total"], 1), 4),
            }
    return results


def main():
    """Runs the flip test, reads the repair test from step 6, writes the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assistant", default="llama3.1:8b")
    ap.add_argument("--judge", default="qwen3:32b")
    ap.add_argument("--per-task", type=int, default=40, help="turns sampled per task (default 40)")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--experiment-out", default=str(EXPERIMENT_OUT), help="where step 6 saved its results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out, experiment_out = Path(args.out), Path(args.experiment_out)
    out.mkdir(parents=True, exist_ok=True)

    assistant = OllamaClient(args.assistant, base_url=args.base_url, seed=args.seed)
    judge = OllamaClient(args.judge, base_url=args.base_url, think=False, max_tokens=JUDGE_MAX_TOKENS, seed=args.seed)
    try:
        available = assistant.available_models()
    except OllamaError as e:
        sys.exit(str(e))
    missing = [m for m in (args.assistant, args.judge) if not model_present(m, available)]
    if missing:
        sys.exit(f"Not pulled yet: {', '.join(missing)}")

    thresholds = load_thresholds(THRESHOLDS)
    turns = sample_turns(load_timelines(), args.per_task, args.seed)
    print(f"A. Flip test on {len(turns)} turns")
    gen = Generator(assistant, judge, out, experiment_out)
    records = flip_test(turns, gen, thresholds, args.seed)
    with open(out / "edits.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    flips = summarize_flips(records)
    repair = repair_test(thresholds, experiment_out)
    (out / "scores.json").write_text(json.dumps({"flip": flips, "repair": repair}, indent=1), encoding="utf-8")

    lines = ["# Hand-edit test", "",
             f"## A. Flip test: one setting changed by hand ({len(turns)} turns, {flips['all']['edits']} edits)", "",
             "success: the edited response follows the new value. before: the response already did "
             "before the edit. effect: success minus before. preserved: the other settings the "
             "response followed before the edit, still followed after it.", "",
             "| Edit | edits | success | before | effect | preserved |", "|---|---|---|---|---|---|"]
    order = ["all"] + list(CONCEPTS) + sorted(k for k in flips if "=" in k)
    for k in order:
        if k in flips:
            f = flips[k]
            p = "-" if f["preserved"] is None else f"{f['preserved']:.3f}"
            lines.append(f"| {k} | {f['edits']} | {f['success']:.3f} | {f['before']:.3f} | {f['effect']:+.3f} | {p} |")
    if repair:
        rs = list(repair.values())
        lines += ["", "## B. Repair test: the reader's misread settings corrected by hand", "",
                  "On turns where the trained reader filed a wrong setting: FVS of the response given the "
                  "reader's settings, and of the response given the corrected settings.", "",
                  "| | turns with a misread | FVS as misread | FVS corrected |", "|---|---|---|---|",
                  f"| reader ({len(rs)} runs) | {' / '.join(str(r['turns_with_a_misread']) for r in rs)} | "
                  f"{mean_sd([r['FVS_misread'] for r in rs])} | {mean_sd([r['FVS_corrected'] for r in rs])} |"]
    else:
        lines += ["", "B. Repair test skipped: no step 6 results with a trained reader in outputs/experiment/."]
    text = "\n".join(lines)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    print(f"\n{gen.new} new responses generated. Saved: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
