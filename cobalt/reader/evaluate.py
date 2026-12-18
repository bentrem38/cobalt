"""
evaluate.py - scores trained reader checkpoints on the held-out test data.

Scores every checkpoint in checkpoints/reader/ (or the ones named) on the test split,
and on test_human once it has messages, then reports each seed and the mean and
standard deviation across seeds. These are the numbers for the report; checkpoints
were chosen on validation only, so the test data plays no part in training or selection.

Run from the repository root:
    python -m cobalt.reader.evaluate
    python -m cobalt.reader.evaluate --runs deberta-v3-base_seed0 deberta-v3-base_seed1

Writes:
    outputs/reader/test_scores.json   every score, per run and split
    outputs/reader/test_summary.md    a readable table of the main scores
"""
import argparse
import json
import statistics

import torch

from cobalt.reader.data import decode_slots, load_split
from cobalt.reader.metrics import all_scores
from cobalt.reader.model import Reader, predict
from cobalt.schema import FINAL, REPO

CKPT_ROOT = REPO / "checkpoints" / "reader"
OUT = REPO / "outputs" / "reader"
SPLITS = ["test", "test_human"]


def score_run(reader, examples):
    preds = predict(reader.model, reader.tokenizer, examples, reader.max_length, device=reader.device)
    golds = [decode_slots(e["slots"], e["task"]) for e in examples]
    pred_lists = [decode_slots(p["slots"], e["task"]) for p, e in zip(preds, examples)]
    return all_scores(examples, golds, pred_lists, [p["evidence"] for p in preds])


def main_numbers(s):
    """The handful of numbers shown in the summary table."""
    p = s["preferences"]
    row = {f"F1 {lvl}": p[lvl]["f1"] for lvl in ("concept", "value", "scope", "full")}
    row["exact match"] = s["exact_match"]
    for src, v in s["exact_match_by_source"].items():
        row[f"exact ({src})"] = v
    row["false alarms"] = s["negative_fp_rate"]
    row["evidence F1"] = s["evidence_f1"]["overall"]
    for c, v in s["per_concept_f1"].items():
        row[f"F1 {c}"] = v
    return row


def mean_sd(values):
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", help="checkpoint folder names (default: all in checkpoints/reader/)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.runs:
        runs = args.runs
    elif CKPT_ROOT.exists():
        runs = sorted(p.name for p in CKPT_ROOT.iterdir() if (p / "reader_config.json").exists())
    else:
        runs = []
    if not runs:
        raise SystemExit(f"No checkpoints found in {CKPT_ROOT}. Train first: python -m cobalt.reader.train")

    data = {}
    for split in SPLITS:
        if (FINAL / f"{split}.jsonl").exists():
            examples = load_split(split)
            if examples:
                data[split] = examples
    print("Scoring on:", ", ".join(f"{s} ({len(e)} messages)" for s, e in data.items()))
    if "test_human" not in data:
        print("test_human has no messages yet; it will be scored once the human-written file is added.")

    results = {}
    for run in runs:
        reader = Reader.load(CKPT_ROOT / run, device=args.device)
        results[run] = {split: score_run(reader, ex) for split, ex in data.items()}
        t = results[run]["test"]
        print(f"{run}: test preference F1 {t['preferences']['full']['f1']:.4f}, "
              f"exact match {t['exact_match']:.4f}, evidence F1 {t['evidence_f1']['overall']:.4f}")
        del reader
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "test_scores.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    lines = ["# Reader scores on held-out data", "",
             f"Checkpoints: {', '.join(runs)}. Values are the mean ± standard deviation across them.", ""]
    for split in data:
        rows = [main_numbers(results[r][split]) for r in runs]
        keys = list(rows[0])
        lines += [f"## {split} ({len(data[split])} messages)", "", "| Measure | Score |", "|---|---|"]
        lines += [f"| {k} | {mean_sd([r[k] for r in rows if k in r])} |" for k in keys]
        lines.append("")
    (OUT / "test_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"Saved: {OUT / 'test_scores.json'}")
    print(f"       {OUT / 'test_summary.md'}")


if __name__ == "__main__":
    main()
