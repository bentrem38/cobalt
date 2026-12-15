"""
04_build_dataset.py - merges every source into the final train, validation and test files.

Usage:   python3 scripts/04_build_dataset.py
Reads:   data/raw/template_items.jsonl      (step 01)
         data/interim/paraphrases.jsonl     (step 02, optional)
         data/interim/human.jsonl           (step 03, optional)
Writes:  data/final/train.jsonl, val.jsonl, test.jsonl, test_human.jsonl, all.jsonl
         data/final/build_report.json

How sources are merged:
  1. Exact duplicates (same text after lowercasing and removing punctuation,
     same task context) are kept once. Priority: human > template > paraphrase.
  2. If two copies of the same message carry different labels, the
     higher-priority one wins and the clash is listed in the report.
  3. A paraphrase that is nearly identical (90%+ word overlap, ignoring the
     attached request) to a message in a DIFFERENT split is dropped, so the
     test set never contains wording the model trained on.
  4. Every record is checked against the schema and the labeling rules in common.py.
  5. Each preference gets "spans": character offsets of its evidence words,
     for models that tag words rather than read whole messages.
Rerunning it is always safe: it rebuilds from the inputs every time.
"""
import json
import random
import sys
from collections import Counter, defaultdict

from common import (FINAL, INTERIM, RAW, SEED, add_spans, check_record, jaccard,
                    label_signature, norm, read_jsonl, tokens, write_jsonl)

PRIORITY = {"human": 0, "template": 1, "negative": 1, "paraphrase": 2}
NEAR_DUP = 0.9


def core_tokens(r):
    """Words of the message without its attached task request."""
    t = tokens(r["text"])
    if r.get("request_text"):
        t -= tokens(r["request_text"])
    return t


def main():
    templates = read_jsonl(RAW / "template_items.jsonl")
    if not templates:
        sys.exit("No template items. Run scripts/01_generate.py first.")
    paraphrases = read_jsonl(INTERIM / "paraphrases.jsonl")
    humans = read_jsonl(INTERIM / "human.jsonl")
    report = {"inputs": {"template_and_negative": len(templates),
                         "paraphrase": len(paraphrases), "human": len(humans)},
              "dropped": Counter(), "label_clashes": []}

    # 1-2. exact duplicates
    allrecs = sorted(templates + paraphrases + humans, key=lambda r: PRIORITY[r["source"]])
    kept, by_key = [], {}
    for r in allrecs:
        bad = check_record(r)
        if bad:
            report["dropped"]["failed schema check"] += 1
            continue
        key = (norm(r["text"]), r["task_context"])
        if key in by_key:
            first = by_key[key]
            if label_signature(first) != label_signature(r):
                report["label_clashes"].append({"text": r["text"], "kept": first["source"],
                                                "dropped": r["source"]})
            report["dropped"][f"exact duplicate ({r['source']})"] += 1
            continue
        by_key[key] = r
        kept.append(r)

    # 3. near-duplicate paraphrases across splits
    groups = defaultdict(list)
    for r in kept:
        if r["split"] != "test_human":
            groups[label_signature(r)].append(r)
    drop_ids = set()
    for group in groups.values():
        toks = {r["id"]: core_tokens(r) for r in group}
        for p in (r for r in group if r["source"] == "paraphrase"):
            for other in group:
                if other["split"] != p["split"] and other["id"] != p["id"] \
                        and jaccard(toks[p["id"]], toks[other["id"]]) >= NEAR_DUP:
                    drop_ids.add(p["id"])
                    break
    report["dropped"]["paraphrase too close to another split"] = len(drop_ids)
    kept = [r for r in kept if r["id"] not in drop_ids]

    # human messages that look like training data: warn only
    train_toks = [core_tokens(r) for r in kept if r["split"] == "train"]
    report["human_near_train"] = sum(
        1 for h in kept if h["source"] == "human"
        and any(jaccard(core_tokens(h), t) >= NEAR_DUP for t in train_toks))

    # write the splits
    kept = [add_spans(r) for r in kept]
    rng = random.Random(SEED)
    for split in ("train", "val", "test", "test_human"):
        rows = [r for r in kept if r["split"] == split]
        rng.shuffle(rows)
        write_jsonl(FINAL / f"{split}.jsonl", rows)
    write_jsonl(FINAL / "all.jsonl", kept)

    report["dropped"] = dict(report["dropped"])
    report["output"] = dict(Counter(r["split"] for r in kept))
    report["by_source"] = dict(Counter(r["source"] for r in kept))
    report["by_kind"] = dict(Counter(r.get("kind", "?") for r in kept))
    (FINAL / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Final dataset written to data/final/")
    print("  per split: ", report["output"])
    print("  per source:", report["by_source"])
    print("  dropped:   ", report["dropped"])
    if report["label_clashes"]:
        print(f"  WARNING: {len(report['label_clashes'])} label clash(es); see build_report.json")
    if report["human_near_train"]:
        print(f"  NOTE: {report['human_near_train']} human message(s) are nearly identical to training data")
    print("Next: python scripts/05_validate.py")


if __name__ == "__main__":
    main()
