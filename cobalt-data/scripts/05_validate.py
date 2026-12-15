"""05_validate.py - checks the final dataset and reports progress against targets.

It reads every split in data/final/, checks each record, and writes a report
that separates errors from targets.

Errors make the dataset unusable, and the script then exits with code 1, so
rebuild.py and the GitHub Dataset check fail:
  - a record breaks the schema or the labeling rules in common.py
    (including evidence words that do not appear in the message)
  - two records share an id, or the same message appears in two splits
  - a phrase family appears in more than one split (test wording leaked into train)
Targets are a progress meter, and missing one is only a warning:
  - sizes, balance across concept values and scopes, the shares of paraphrases,
    human-written messages and negatives, and enough messages whose preferences
    differ in scope or duration

Usage:   python3 scripts/05_validate.py
Writes:  data/final/validation_report.md  (also printed)
"""
import sys
from collections import Counter, defaultdict

from common import CONCEPTS, FINAL, OTHER, check_record, norm, read_jsonl

TARGETS = {
    "total messages": 3000,
    "paraphrases": 700,
    "human-written messages": 80,
    "per concept value in train": 150,
    "per concept value in val": 30,
    "per concept value in test": 30,
    "per scope in train": 150,
    "'other' preferences in train": 100,
    "negatives share (%)": 8,
    "one-off share of preferences (%)": 25,
    "cross-task share of preferences (%)": 8,
    "messages mixing scopes or durations (%)": 8,
}


def main():
    splits = {s: read_jsonl(FINAL / f"{s}.jsonl") for s in ("train", "val", "test", "test_human")}
    allrecs = [r for rows in splits.values() for r in rows]
    if not allrecs:
        sys.exit("No final data. Run scripts/04_build_dataset.py first.")
    errors, lines = [], []

    # --- errors ------------------------------------------------------------
    for r in allrecs:
        for e in check_record(r):
            errors.append(f"{r.get('id')}: {e}")
    ids = Counter(r["id"] for r in allrecs)
    errors += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    where = defaultdict(set)
    for r in allrecs:
        where[(norm(r["text"]), r["task_context"])].add(r["split"])
    errors += [f"same message in splits {sorted(s)}: {k[0][:60]}" for k, s in where.items() if len(s) > 1]
    fam_splits = defaultdict(set)
    for r in allrecs:
        if r["source"] == "human":
            continue
        for fam in r["template_family"].split("+"):
            fam_splits[fam].add(r["split"])
    errors += [f"family {f} appears in splits {sorted(s)}" for f, s in fam_splits.items() if len(s) > 1]

    # --- progress against targets -----------------------------------------
    def row(name, value, target):
        ok = value >= target
        lines.append(f"| {name} | {value} | {target} | {'OK' if ok else 'BELOW'} |")
        return ok

    def prefs_of(rows):
        return [(r, p) for r in rows for p in r["preferences"]]

    lines += ["| Measure | Now | Target | Status |", "|---|---|---|---|"]
    allp = prefs_of(allrecs)
    row("total messages", len(allrecs), TARGETS["total messages"])
    row("paraphrases", sum(r["source"] == "paraphrase" for r in allrecs), TARGETS["paraphrases"])
    row("human-written messages", len(splits["test_human"]), TARGETS["human-written messages"])
    for split in ("train", "val", "test"):
        cv = Counter((p["concept"], p["value"]) for _, p in prefs_of(splits[split]) if p["concept"] != OTHER)
        worst = min((cv.get((c, v), 0), f"{c}={v}") for c, vals in CONCEPTS.items() for v in vals)
        row(f"smallest concept value in {split} ({worst[1]})", worst[0], TARGETS[f"per concept value in {split}"])
    sc = Counter(p["scope"] for _, p in prefs_of(splits["train"]))
    worst_scope = min((sc.get(s, 0), s) for s in ("tutoring", "email", "editing", "all"))
    row(f"smallest scope in train ({worst_scope[1]})", worst_scope[0], TARGETS["per scope in train"])
    row("'other' preferences in train", sum(p["concept"] == OTHER for _, p in prefs_of(splits["train"])),
        TARGETS["'other' preferences in train"])
    neg_share = round(100 * sum(not r["has_preference"] for r in allrecs) / len(allrecs), 1)
    row("negatives share (%)", neg_share, TARGETS["negatives share (%)"])
    one_off = round(100 * sum(p["duration"] == "one_off" for _, p in allp) / max(1, len(allp)), 1)
    row("one-off share of preferences (%)", one_off, TARGETS["one-off share of preferences (%)"])
    cross = round(100 * sum(p["scope"] not in (r["task_context"], "all") for r, p in allp) / max(1, len(allp)), 1)
    row("cross-task share of preferences (%)", cross, TARGETS["cross-task share of preferences (%)"])
    mixing = sum(len({(p["scope"], p["duration"]) for p in r["preferences"]}) > 1 for r in allrecs)
    row("messages mixing scopes or durations (%)", round(100 * mixing / len(allrecs), 1),
        TARGETS["messages mixing scopes or durations (%)"])

    # --- descriptive tables ----------------------------------------------
    lines += ["", "Counts per split and source:", ""]
    lines += ["| Split | Messages | Preferences | Template | Paraphrase | Negative | Human |",
              "|---|---|---|---|---|---|---|"]
    for s, rows in splits.items():
        c = Counter(r["source"] for r in rows)
        lines.append(f"| {s} | {len(rows)} | {len(prefs_of(rows))} | {c['template']} | {c['paraphrase']} "
                     f"| {c['negative']} | {c['human']} |")
    lines += ["", "Preferences across all splits:", ""]
    for c, vals in CONCEPTS.items():
        counts = Counter(p["value"] for _, p in allp if p["concept"] == c)
        lines.append(f"- {c}: " + ", ".join(f"{v} {counts[v]}" for v in vals))
    lines.append(f"- other: {sum(p['concept'] == OTHER for _, p in allp)}")
    for f in ("scope", "duration", "scope_basis", "duration_basis"):
        lines.append(f"- {f}: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(p[f] for _, p in allp).items())))
    lines.append("- preferences per message: " + ", ".join(
        f"{k}: {v}" for k, v in sorted(Counter(len(r["preferences"]) for r in allrecs).items())))
    lines.append("- message kinds: " + ", ".join(
        f"{k} {v}" for k, v in sorted(Counter(r.get("kind", "?") for r in allrecs).items())))
    avg = sum(len(r["text"].split()) for r in allrecs) / len(allrecs)
    lines.append(f"- average length: {avg:.1f} words")

    head = ["# Validation report", "", f"Errors: {len(errors)}", ""]
    if errors:
        head += ["First errors:", ""] + [f"- {e}" for e in errors[:30]] + [""]
    report = "\n".join(head + lines) + "\n"
    (FINAL / "validation_report.md").write_text(report, encoding="utf-8")
    print(report)
    if errors:
        sys.exit(f"{len(errors)} error(s). Fix them before modeling.")
    print("No errors. The dataset is safe to use.")


if __name__ == "__main__":
    main()
