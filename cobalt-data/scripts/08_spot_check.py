"""08_spot_check.py - samples finished messages for manual review.

Each row shows a message and, for each preference, its label and evidence, e.g.
    length=short <- 'keep it brief' | scope email <- 'for my emails' | lasting <- 'From now on'
The 'looks_right' column takes yes or no (are the labels AND the evidence right?)
and 'comment' records the reason for a no. The 'template_family' column identifies
the template row behind an error.

Unlike the agreement study (06_annotation.py), the reviewer sees the labels and
confirms them, so a spot check finds template errors quickly but does not measure
how clear the rules are.

Usage
-----
    python3 scripts/08_spot_check.py                              30 random training messages
    python3 scripts/08_spot_check.py --split test --n 40
    python3 scripts/08_spot_check.py --source paraphrase --n 20   accepted paraphrases only
    python3 scripts/08_spot_check.py --split test_human --n 30    human-written messages
Writes:  annotation/spot_check_<split>.csv, or spot_check_<split>_<source>.csv
"""
import argparse
import random
import sys

from common import ANNOT, FINAL, SEED, explain, read_jsonl, write_csv

COLS = ["no", "id", "source", "kind", "template_family", "task_context", "text",
        "reasoning", "looks_right", "comment"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "test_human"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--source", choices=["template", "paraphrase", "negative", "human"],
                    help="only messages from this source (e.g. paraphrase)")
    args = ap.parse_args()

    recs = read_jsonl(FINAL / f"{args.split}.jsonl")
    if not recs:
        sys.exit(f"No data in data/final/{args.split}.jsonl. Run scripts/04_build_dataset.py first.")
    if args.source:
        recs = [r for r in recs if r["source"] == args.source]
        if not recs:
            sys.exit(f"No {args.source} messages in data/final/{args.split}.jsonl yet.")
    rng = random.Random(SEED + args.n)
    # take some of every source present, so paraphrases and negatives are always looked at
    by_source = {}
    for r in recs:
        by_source.setdefault(r["source"], []).append(r)
    per = max(1, args.n // len(by_source))
    picked = []
    for rows in by_source.values():
        picked += rng.sample(rows, min(per, len(rows)))
    rest = [r for r in recs if r not in picked]
    picked += rng.sample(rest, max(0, min(args.n - len(picked), len(rest))))
    rng.shuffle(picked)

    out = []
    for i, r in enumerate(picked, 1):
        reasoning = "\n".join(explain(p) for p in r["preferences"]) or "no preference"
        out.append({"no": i, "id": r["id"], "source": r["source"], "kind": r.get("kind", ""),
                    "template_family": r.get("template_family", ""),
                    "task_context": r["task_context"], "text": r["text"], "reasoning": reasoning,
                    "looks_right": "", "comment": ""})
    path = ANNOT / f"spot_check_{args.split}{'_' + args.source if args.source else ''}.csv"
    write_csv(path, out, COLS)
    print(f"Wrote {len(out)} messages to annotation/{path.name}. Review it in the 'looks_right' column.")


if __name__ == "__main__":
    main()
