"""
evaluate.py - scores the memory conditions on the 40 timelines at the SETTINGS level:
what the assistant would be told at each turn, compared with the gold settings.
No language model is involved, so this measures the memory itself. Step 6 measures
whether the assistant's responses follow these settings.

Conditions
    no_memory           nothing carried between turns (gold preferences)
    everywhere          latest value of each concept applied to every task, forever (gold)
    cobalt_gold         COBALT's store with the gold preferences; must score perfectly
    cobalt_reader       COBALT's store with a trained reader; one row per checkpoint,
                        then the mean and standard deviation

Measures (over all turns of all timelines)
    applied     of the settings that SHOULD apply, the share the condition gets right
    leaked      of the stored settings that must NOT apply, the share the condition
                applies anyway; also split by reason: another task, an expired one-off,
                or a setting the user replaced
    spurious    of the concepts that should be left unspecified, the share where the
                condition sets something
    turn exact  share of turns where every setting is exactly right
For the trained reader, each wrong turn is also traced to its cause: a misread of that
turn's own message, or a misread earlier in the timeline that stayed in the store.

Run from the repository root:
    python -m cobalt.settings.evaluate
    python -m cobalt.settings.evaluate --runs deberta-v3-base_seed0

Writes outputs/settings/settings_scores.json and outputs/settings/settings_summary.md
"""
import argparse
import json
from collections import Counter

from cobalt.reader.data import canonical
from cobalt.runs import CKPT_ROOT, list_checkpoints, mean_sd
from cobalt.schema import CONCEPTS, FINAL, REPO, UNSPEC
from cobalt.settings.conditions import gold_reads, run

OUT = REPO / "outputs" / "settings"
REASONS = ["other_task", "expired_one_off", "superseded"]


def load_timelines():
    """The 40 evaluation timelines from cobalt-data/data/final/timelines.jsonl."""
    with open(FINAL / "timelines.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score(timelines, actives, reads=None):
    """actives[i][k]: settings given at turn k of timeline i. reads: the preferences the
    condition read at each turn (for tracing reader errors), or None."""
    c = Counter()
    for i, tl in enumerate(timelines):
        gold = gold_reads(tl)
        for k, turn in enumerate(tl["turns"]):
            want, got = turn["gold_active"], actives[i][k]
            for concept in CONCEPTS:
                if want[concept] != UNSPEC:
                    c["should_apply"] += 1
                    c["applied"] += got[concept] == want[concept]
                else:
                    c["should_be_empty"] += 1
                    c["spurious"] += got[concept] != UNSPEC
            # A must-not setting leaks when the condition gives exactly that value for
            # that concept; reasons look like "other_task:email", so keep the part before ":"
            for d in turn["gold_inactive"]:
                reason = d["reason"].split(":")[0]
                hit = got[d["concept"]] == d["value"]
                c["must_not"] += 1
                c["leaked"] += hit
                c[f"must_not_{reason}"] += 1
                c[f"leaked_{reason}"] += hit
            right = got == want
            c["turns"] += 1
            c["turn_exact"] += right
            # Tracing a wrong turn: if the reader read this turn's message correctly, the
            # error must come from something misread earlier that is still in the store
            if reads is not None and not right:
                named = lambda prefs: {t for t in canonical(prefs) if t[0] in CONCEPTS}
                if named(reads[i][k]) != named(gold[k]):
                    c["wrong_from_this_turn"] += 1
                else:
                    c["wrong_carried_over"] += 1
    rate = lambda a, b: round(c[a] / c[b], 4) if c[b] else None
    out = {
        "applied": rate("applied", "should_apply"),
        "leaked": rate("leaked", "must_not"),
        **{f"leaked_{r}": rate(f"leaked_{r}", f"must_not_{r}") for r in REASONS},
        "spurious": rate("spurious", "should_be_empty"),
        "turn_exact": rate("turn_exact", "turns"),
        "counts": {k: c[k] for k in ("turns", "should_apply", "must_not", "should_be_empty")},
    }
    if reads is not None:
        out["wrong_turns_from_this_turn"] = c["wrong_from_this_turn"]
        out["wrong_turns_carried_over"] = c["wrong_carried_over"]
    return out


def evaluate_condition(timelines, condition, reads_per_timeline):
    """The settings a condition gives at every turn of every timeline."""
    return [run(condition, tl, reads) for tl, reads in zip(timelines, reads_per_timeline)]


def reader_reads(reader, timelines):
    """Reads every turn's message once, in a single batch."""
    items = [(t["user_message"], t["task"]) for tl in timelines for t in tl["turns"]]
    flat = reader.read_many(items)
    out, pos = [], 0
    for tl in timelines:
        n = len(tl["turns"])
        out.append(flat[pos:pos + n])
        pos += n
    return out


def main():
    """Scores the three baselines, then each reader checkpoint, and writes the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", help="reader checkpoint folders (default: all in checkpoints/reader/)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    timelines = load_timelines()
    gold = [gold_reads(tl) for tl in timelines]
    results = {}
    for name, cond in [("no_memory", "no_memory"), ("everywhere", "everywhere"), ("cobalt_gold", "cobalt")]:
        results[name] = score(timelines, evaluate_condition(timelines, cond, gold))
    if results["cobalt_gold"]["turn_exact"] != 1.0:
        raise SystemExit("cobalt_gold should match the gold settings exactly; the store wiring is broken.")

    runs = args.runs or list_checkpoints()
    if runs:
        from cobalt.reader.model import Reader   # imported here so the baselines run without torch
        for run_name in runs:
            reader = Reader.load(CKPT_ROOT / run_name, device=args.device)
            reads = reader_reads(reader, timelines)
            results[f"cobalt_reader:{run_name}"] = score(
                timelines, evaluate_condition(timelines, "cobalt", reads), reads)
            del reader
    else:
        print(f"No reader checkpoints in {CKPT_ROOT}; showing the baselines only.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "settings_scores.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    n = results["no_memory"]["counts"]
    measures = ["applied", "leaked"] + [f"leaked_{r}" for r in REASONS] + ["spurious", "turn_exact"]
    rows = [("no_memory", [results["no_memory"]]), ("everywhere", [results["everywhere"]]),
            ("cobalt_gold", [results["cobalt_gold"]])]
    reader_rows = [v for k, v in results.items() if k.startswith("cobalt_reader:")]
    if reader_rows:
        rows.append((f"cobalt_reader ({len(reader_rows)} runs)", reader_rows))
    lines = ["# Settings given to the assistant, compared with the gold settings", "",
             f"{len(timelines)} timelines, {n['turns']} turns; {n['should_apply']} settings that should apply, "
             f"{n['must_not']} stored settings that must not apply. Higher is better for applied and "
             "turn exact; lower is better for leaked and spurious.", "",
             "| Condition | " + " | ".join(measures) + " |", "|---" * (len(measures) + 1) + "|"]
    for name, rs in rows:
        lines.append(f"| {name} | " + " | ".join(mean_sd([r[m] for r in rs]) for m in measures) + " |")
    if reader_rows:
        lines += ["", "Wrong turns with the trained reader, by cause (summed over runs):", "",
                  f"- misread of that turn's own message: {sum(r['wrong_turns_from_this_turn'] for r in reader_rows)}",
                  f"- earlier misread still in the store: {sum(r['wrong_turns_carried_over'] for r in reader_rows)}"]
    summary = "\n".join(lines)
    (OUT / "settings_summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"\nSaved: {OUT / 'settings_scores.json'}\n       {OUT / 'settings_summary.md'}")


if __name__ == "__main__":
    main()
