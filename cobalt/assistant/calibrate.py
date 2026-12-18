"""
calibrate.py - checks the assistant and judge models, and measures what the response
checkers need before the comparison runs.

checkers.py decides "short" and "detailed" by word count (SHORT_MAX and DETAILED_MIN).
Its notes say to set these once, from the assistant's own responses, and then fix them
before any condition is compared, so the thresholds cannot favour one condition. This
script collects those responses. It uses only requests marked "train" in
templates/requests.csv, so none of the timeline requests are seen before the comparison.

For each sampled request it asks the assistant three times:
    default    no saved preferences
    short      told to keep the response short
    detailed   told to give a long, detailed response
and records word count, bullet lines and emojis. It also runs the judge on the default
responses to check that its answers parse, and shows the judge's view of the default tone
and editing behaviour.

The suggested thresholds are the point that separates "told short" from "told detailed":
SHORT_MAX at the 90th percentile of the short responses, DETAILED_MIN at the 10th
percentile of the detailed ones. The group decides the final values, enters them in
cobalt-data/scripts/checkers.py, and does not change them afterwards.

Run from the repository root, with your Ollama server running:
    python -m cobalt.assistant.calibrate
    python -m cobalt.assistant.calibrate --n 5           # quick check
Responses are saved as they arrive, so a rerun continues where it stopped.

Writes outputs/assistant/calibration.jsonl and outputs/assistant/calibration_summary.md
"""
import argparse
import csv
import json
import random
from collections import Counter
import sys

from cobalt.assistant.llm import JUDGE_MAX_TOKENS, OllamaClient, OllamaError, model_present
from cobalt.assistant.prompt import build_messages
from cobalt.schema import DATA_DIR, REPO, TASKS

import checkers  # noqa: E402  (cobalt-data/scripts/checkers.py, on the path via cobalt.schema)

OUT = REPO / "outputs" / "assistant"
VARIANTS = {"default": {}, "short": {"length": "short"}, "detailed": {"length": "detailed"}}


def train_requests(n, seed):
    """n requests per task, sampled reproducibly from those marked "train" in requests.csv."""
    rows = list(csv.DictReader(open(DATA_DIR / "templates" / "requests.csv", encoding="utf-8")))
    rng = random.Random(seed)
    out = {}
    for task in TASKS:
        pool = [r for r in rows if r["task"] == task and r["use"] == "train"]
        out[task] = rng.sample(pool, min(n, len(pool)))
    return out


def percentiles(values):
    """Nearest-rank percentiles of a list of word counts."""
    v = sorted(values)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return {"min": v[0], "p10": q(0.1), "p25": q(0.25), "median": q(0.5),
            "p75": q(0.75), "p90": q(0.9), "max": v[-1]}


def check_models(clients):
    """Stops with the exact pull commands if a model is missing from the server."""
    available = clients[0].available_models()
    missing = [c.model for c in clients if not model_present(c.model, available)]
    if missing:
        port = clients[0].base_url.rsplit(":", 1)[-1]
        pulls = "\n".join(f"  OLLAMA_HOST=127.0.0.1:{port} ollama pull {m}" for m in missing)
        raise SystemExit(f"Not pulled yet: {', '.join(missing)}. Pull with:\n{pulls}")
    print("Models found:", ", ".join(c.model for c in clients))


def main():
    """Generates and judges the calibration responses (resumable), then summarizes."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assistant", default="llama3.1:8b")
    ap.add_argument("--judge", default="qwen3:32b")
    ap.add_argument("--n", type=int, default=20, help="requests per task (default 20)")
    ap.add_argument("--base-url", default=None, help="Ollama address (default COBALT_OLLAMA_URL or http://localhost:11435)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    assistant = OllamaClient(args.assistant, base_url=args.base_url, seed=args.seed)
    judge = OllamaClient(args.judge, base_url=args.base_url, think=False, max_tokens=JUDGE_MAX_TOKENS, seed=args.seed)
    try:
        check_models([assistant, judge])
    except OllamaError as e:
        sys.exit(str(e))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "calibration.jsonl"
    done = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            done[(r["model"], r["request_id"], r["variant"])] = r
    requests = train_requests(args.n, args.seed)
    todo = [(t, r, v) for t in TASKS for r in requests[t] for v in VARIANTS
            if (args.assistant, r["request_id"], v) not in done]
    print(f"{sum(len(v) for v in requests.values()) * len(VARIANTS)} responses needed, "
          f"{len(todo)} still to generate")

    with open(path, "a", encoding="utf-8") as f:
        for i, (task, req, variant) in enumerate(todo, 1):
            response = assistant.chat(build_messages(VARIANTS[variant], req["text"]))
            rec = {"model": args.assistant, "task": task, "request_id": req["request_id"],
                   "variant": variant, "request": req["text"], "response": response,
                   "words": checkers.word_count(response), "bullet_lines": checkers.bullet_lines(response),
                   "has_emoji": checkers.EMOJI_RE.search(response) is not None}
            if variant == "default":
                raw = judge.chat([{"role": "user", "content": checkers.judge_prompt(req["text"], response)}])
                rec["judge_raw"], rec["judge"] = raw, checkers.parse_judge(raw)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[(args.assistant, req["request_id"], variant)] = rec
            print(f"  [{i}/{len(todo)}] {task} {req['request_id']} {variant}: {rec['words']} words")

    wanted = {(args.assistant, r["request_id"], v) for t in TASKS for r in requests[t] for v in VARIANTS}
    recs = [r for k, r in done.items() if k in wanted]
    summary(recs, args)


def summary(recs, args):
    """Word-count tables per variant and task, suggested thresholds, default behaviour."""
    by = lambda variant, task=None: [r for r in recs if r["variant"] == variant and (task is None or r["task"] == task)]
    lines = [f"# Calibration: {args.assistant} (judge {args.judge})", "",
             f"{len(recs)} responses on requests marked train, {args.n} per task.", "",
             "## Word counts", "", "| Variant | Task | min | p10 | p25 | median | p75 | p90 | max |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        for t in TASKS + [None]:
            rs = by(v, t)
            if rs:
                p = percentiles([r["words"] for r in rs])
                lines.append(f"| {v} | {t or 'all'} | " + " | ".join(str(p[k]) for k in
                             ("min", "p10", "p25", "median", "p75", "p90", "max")) + " |")

    short = [r["words"] for r in by("short")]
    detailed = [r["words"] for r in by("detailed")]
    default = [r["words"] for r in by("default")]
    # Suggested cutoffs, rounded outward to a multiple of 10: SHORT_MAX up from the
    # 90th percentile of told-short answers, DETAILED_MIN down from the 10th percentile
    # of told-detailed ones, so about 90% of instructed answers count as following
    s_max = -(-percentiles(short)["p90"] // 10) * 10
    d_min = percentiles(detailed)["p10"] // 10 * 10
    share = lambda xs, f: f"{sum(map(f, xs))}/{len(xs)}"
    lines += ["", "## Thresholds", "",
              f"Current values in checkers.py: SHORT_MAX = {checkers.SHORT_MAX}, DETAILED_MIN = {checkers.DETAILED_MIN}.",
              f"Suggested from these responses: SHORT_MAX = {s_max}, DETAILED_MIN = {d_min}.", "",
              "| | told short, counted short | told detailed, counted detailed | default counted short | default counted detailed |",
              "|---|---|---|---|---|"]
    for name, a, b in [("current", checkers.SHORT_MAX, checkers.DETAILED_MIN), ("suggested", s_max, d_min)]:
        lines.append(f"| {name} ({a} / {b}) | {share(short, lambda w: w <= a)} | {share(detailed, lambda w: w >= b)} "
                     f"| {share(default, lambda w: w <= a)} | {share(default, lambda w: w >= b)} |")
    if s_max >= d_min:
        lines += ["", "Warning: the short and detailed responses overlap, so no pair of thresholds separates "
                      "them cleanly. Look at the longest 'short' and shortest 'detailed' responses in calibration.jsonl."]

    judged = [r for r in by("default") if "judge" in r]
    parsed = [r for r in judged if r["judge"]]
    lines += ["", "## Default behaviour", "",
              f"- Responses with 3 or more bullet lines: {share(by('default'), lambda r: r['bullet_lines'] >= 3)}",
              f"- Responses with no bullet lines: {share(by('default'), lambda r: r['bullet_lines'] == 0)}",
              f"- Responses with an emoji: {share(by('default'), lambda r: r['has_emoji'])}",
              f"- Judge answers that parsed: {len(parsed)}/{len(judged)}",
              f"- Judge's tone for default responses: {dict(Counter(r['judge']['formality'] for r in parsed)) if parsed else '-'}",
              f"- Judge's editing behaviour on editing requests: "
              f"{dict(Counter(r['judge']['edit_mode'] for r in parsed if r['task'] == 'editing')) or '-'}"]
    text = "\n".join(lines)
    (OUT / "calibration_summary.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    print(f"\nSaved: {OUT / 'calibration.jsonl'}\n       {OUT / 'calibration_summary.md'}")


if __name__ == "__main__":
    main()
