"""
run.py - generates the assistant's responses for every memory condition on the
evaluation timelines, and the judge's answers where they are needed.

Conditions (see cobalt/settings/conditions.py)
    no_memory               nothing carried between turns
    everywhere              latest value of each concept applied everywhere, forever
    cobalt_gold             COBALT's store with the correct preferences
    cobalt_reader:<run>     COBALT's store with a trained reader, one per checkpoint

At each turn the assistant gets the same prompt in every condition: a system prompt
listing that condition's settings, plus the user's message (cobalt/assistant/prompt.py).
Turns are answered independently, so the settings are the only memory.

Identical prompts are answered once: generation uses temperature 0 and a fixed seed, so
the same prompt always gets the same response. Many turns have the same settings in
several conditions, which saves most of the work.

Everything is saved as it arrives, so an interrupted run continues where it stopped.
Scoring is a separate step (python -m cobalt.experiment.score), so thresholds can be
changed and rescored without generating again.

Run from the repository root, with your Ollama server running:
    python -m cobalt.experiment.run --timelines 2      # quick check on 2 timelines
    python -m cobalt.experiment.run                    # all 40 timelines

Writes, in outputs/experiment/:
    responses.jsonl   one line per distinct prompt: the prompt and the response
    judgments.jsonl   the judge's answer for responses that need one
    turns.jsonl       one line per condition and turn: the settings given, the gold
                      answers, and which response was used
"""
import argparse
import hashlib
import json
import sys
import time

from cobalt.assistant.llm import OllamaClient, OllamaError, model_present
from cobalt.assistant.prompt import build_messages
from cobalt.schema import REPO, UNSPEC
from cobalt.settings.conditions import gold_reads, run as run_condition
from cobalt.settings.evaluate import load_timelines

import checkers  # noqa: E402  (cobalt-data/scripts/checkers.py)

DEFAULT_OUT = REPO / "outputs" / "experiment"
CKPT_ROOT = REPO / "checkpoints" / "reader"
JUDGED = ("formality", "edit_mode")   # the concepts code cannot check


def prompt_key(messages):
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def read_cache(path, field="key"):
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r[field]] = r
    return out


def needs_judge(turn):
    return (any(turn["gold_active"].get(c, UNSPEC) != UNSPEC for c in JUDGED)
            or any(d["concept"] in JUDGED for d in turn["gold_inactive"]))


def previous_active(prev_store, task, concept):
    """The setting this task had from the store before this turn's message."""
    if prev_store is None:
        return UNSPEC
    return prev_store.get(f"{concept}@{task}", prev_store.get(f"{concept}@all", UNSPEC))


def settings_per_condition(timelines, runs, device):
    gold = [gold_reads(tl) for tl in timelines]
    out = {
        "no_memory": [run_condition("no_memory", tl, g) for tl, g in zip(timelines, gold)],
        "everywhere": [run_condition("everywhere", tl, g) for tl, g in zip(timelines, gold)],
        "cobalt_gold": [run_condition("cobalt", tl, g) for tl, g in zip(timelines, gold)],
    }
    if runs:
        from cobalt.reader.model import Reader
        from cobalt.settings.evaluate import reader_reads
        import torch
        for name in runs:
            reader = Reader.load(CKPT_ROOT / name, device=device)
            reads = reader_reads(reader, timelines)
            out[f"cobalt_reader:{name}"] = [run_condition("cobalt", tl, r) for tl, r in zip(timelines, reads)]
            del reader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assistant", default="llama3.1:8b")
    ap.add_argument("--judge", default="qwen3:32b")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="reader checkpoints (default: all in checkpoints/reader/; pass none for no reader)")
    ap.add_argument("--timelines", type=int, default=0, help="use only the first N timelines (quick check)")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from pathlib import Path
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    assistant = OllamaClient(args.assistant, base_url=args.base_url, seed=args.seed, max_tokens=1500)
    judge = OllamaClient(args.judge, base_url=args.base_url, think=False, max_tokens=200, seed=args.seed)
    try:
        available = assistant.available_models()
    except OllamaError as e:
        sys.exit(str(e))
    missing = [m for m in (args.assistant, args.judge) if not model_present(m, available)]
    if missing:
        sys.exit(f"Not pulled yet: {', '.join(missing)}")

    timelines = load_timelines()
    if args.timelines:
        timelines = timelines[:args.timelines]
    if args.runs is None:
        runs = sorted(p.name for p in CKPT_ROOT.iterdir() if (p / "reader_config.json").exists()) \
            if CKPT_ROOT.exists() else []
    else:
        runs = args.runs
    print(f"{len(timelines)} timelines, reader checkpoints: {', '.join(runs) or 'none'}")
    settings = settings_per_condition(timelines, runs, args.device)

    # One record per condition and turn
    turns, judge_keys = [], set()
    for cond, per_tl in settings.items():
        for tl, actives in zip(timelines, per_tl):
            prev_store = None
            for turn, given in zip(tl["turns"], actives):
                messages = build_messages(given, turn["user_message"])
                key = prompt_key([args.assistant] + messages)
                prev = {c: previous_active(prev_store, turn["task"], c) for c in given}
                turns.append({
                    "condition": cond, "timeline_id": tl["timeline_id"], "turn": turn["turn"],
                    "task": turn["task"], "event": turn["event"], "user_message": turn["user_message"],
                    "given": given, "gold_active": turn["gold_active"],
                    "gold_inactive": turn["gold_inactive"], "previous_active": prev,
                    "key": key, "messages": messages,
                })
                if needs_judge(turn):
                    judge_keys.add(key)
                prev_store = turn["gold_store"]

    # Generate each distinct prompt once
    resp_path, judge_path = out / "responses.jsonl", out / "judgments.jsonl"
    responses, judgments = read_cache(resp_path), read_cache(judge_path)
    todo = {}
    for t in turns:
        if t["key"] not in responses:
            todo.setdefault(t["key"], t)
    print(f"{len(turns)} condition-turns, {len({t['key'] for t in turns})} distinct prompts, "
          f"{len(todo)} still to generate")
    start = time.time()
    with open(resp_path, "a", encoding="utf-8") as f:
        for i, (key, t) in enumerate(todo.items(), 1):
            text = assistant.chat(t["messages"])
            rec = {"key": key, "model": args.assistant, "system": t["messages"][0]["content"],
                   "user": t["user_message"], "response": text}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            responses[key] = rec
            if i % 10 == 0 or i == len(todo):
                rate = (time.time() - start) / i
                print(f"  responses {i}/{len(todo)}  (about {rate * (len(todo) - i) / 60:.0f} min left)")

    todo_j = [k for k in sorted(judge_keys) if k not in judgments]
    print(f"{len(judge_keys)} responses need the judge, {len(todo_j)} still to judge")
    start = time.time()
    with open(judge_path, "a", encoding="utf-8") as f:
        for i, key in enumerate(todo_j, 1):
            r = responses[key]
            raw = judge.chat([{"role": "user", "content": checkers.judge_prompt(r["user"], r["response"])}])
            rec = {"key": key, "model": args.judge, "raw": raw, "parsed": checkers.parse_judge(raw)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo_j):
                rate = (time.time() - start) / i
                print(f"  judged {i}/{len(todo_j)}  (about {rate * (len(todo_j) - i) / 60:.0f} min left)")

    with open(out / "turns.jsonl", "w", encoding="utf-8") as f:
        for t in turns:
            f.write(json.dumps({k: v for k, v in t.items() if k != "messages"}) + "\n")
    print(f"\nDone. Next: python -m cobalt.experiment.score" + (f" --out {out}" if args.out != str(DEFAULT_OUT) else ""))


if __name__ == "__main__":
    main()
