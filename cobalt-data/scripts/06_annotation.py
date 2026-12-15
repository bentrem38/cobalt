"""06_annotation.py - measures inter-annotator agreement on labels and evidence.

Two annotators label the same sample of messages independently. High agreement
indicates that the labeling rules are clear; disagreements point to unclear rules
or faulty templates.

Commands
--------
  sample   Samples messages from the built dataset and writes two identical
           sheets with the labels removed, plus an answer key.
             -> annotation/annotator_A.csv, annotation/annotator_B.csv
             -> annotation/sample_key.jsonl
           The sheets use the same one-row-per-preference format as the
           human-written file (an empty text cell continues the message above;
           label cells stay empty for a message with no preference). Completed
           sheets are read from annotation/annotator_A_done.csv and
           annotation/annotator_B_done.csv.
  agree    Compares the two completed sheets with each other and with the key.
             -> annotation/agreement_report.md   Cohen's kappa per concept, scope
                                                 and duration; evidence overlap
             -> annotation/disagreements.csv     every message with a disagreement

Interpretation: kappa above 0.8 indicates strong agreement, 0.6 to 0.8 acceptable
agreement, and below 0.6 an unclear rule. Evidence overlap is the share of words
selected by both annotators (1.0 means identical).

Usage
-----
    python3 scripts/06_annotation.py sample --n 100      (default n is 150)
    python3 scripts/06_annotation.py agree
"""
import argparse
import random
import sys
from collections import Counter

from common import (ALL_CONCEPTS, ANNOT, FINAL, OTHER, SEED, check_record, clean_words,
                    group_sheet_rows, norm, parse_sheet_prefs, pref_key, read_csv,
                    read_jsonl, write_csv, write_jsonl)

COLS = ["item_no", "id", "task_context", "text", "concept", "value", "value_words", "scope",
        "scope_words", "duration", "duration_words", "update_words", "notes"]


def cmd_sample(args):
    pool = read_jsonl(FINAL / "val.jsonl") + read_jsonl(FINAL / "test.jsonl")
    if not pool:
        sys.exit("No val/test data. Run steps 01-04 first.")
    rng = random.Random(SEED)
    by_source = {s: [r for r in pool if r["source"] == s] for s in ("template", "paraphrase", "negative")}
    # aim for 40% template, 40% paraphrase, 20% negative; fill gaps from templates
    want = {"paraphrase": int(args.n * 0.4), "negative": int(args.n * 0.2)}
    want["template"] = args.n - want["paraphrase"] - want["negative"]
    chosen = []
    for s in ("paraphrase", "negative", "template"):
        k = min(want[s], len(by_source[s]))
        chosen += rng.sample(by_source[s], k)
        if s != "template":
            want["template"] += want[s] - k
    rng.shuffle(chosen)

    rows = [{"item_no": i + 1, "id": r["id"], "task_context": r["task_context"], "text": r["text"]}
            for i, r in enumerate(chosen)]
    write_csv(ANNOT / "annotator_A.csv", rows, COLS)
    write_csv(ANNOT / "annotator_B.csv", rows, COLS)
    write_jsonl(ANNOT / "sample_key.jsonl", chosen)
    print(f"Wrote {len(rows)} messages to annotation/annotator_A.csv and annotator_B.csv")
    print("Sources:", dict(Counter(r["source"] for r in chosen)),
          "| with two preferences:", sum(len(r["preferences"]) > 1 for r in chosen))


def kappa(a, b):
    """Cohen's kappa for two lists of labels."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def word_overlap(a, b):
    """Token F1 between two evidence phrases; both empty counts as full agreement."""
    ta, tb = norm(clean_words(a)).split(), norm(clean_words(b)).split()
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def read_done(path, key):
    if not path.exists():
        sys.exit(f"Missing {path}. Download the filled sheet as CSV to that path.")
    out = {}
    for n, head, rows in group_sheet_rows(read_csv(path)):
        rid = head.get("id")
        if rid not in key:
            print(f"{path.name} row {n}: id '{rid}' is not in the sample; skipped")
            continue
        k = key[rid]
        prefs, problems = parse_sheet_prefs(rows, k["text"], k["task_context"])
        problems += check_record({**k, "preferences": prefs, "has_preference": bool(prefs)})
        if problems:
            print(f"{path.name} row {n}: " + "; ".join(problems[:3]))
        out[rid] = prefs
    return out


def match(pa, pb):
    """Pairs up preferences from two annotators by concept and value (any value for 'other')."""
    pairs, used = [], set()
    for x in pa:
        for j, y in enumerate(pb):
            if j not in used and x["concept"] == y["concept"] and (x["concept"] == OTHER or x["value"] == y["value"]):
                pairs.append((x, y))
                used.add(j)
                break
    return pairs


def concept_label(prefs, c):
    vals = sorted("*" if p["concept"] == OTHER else p["value"] for p in prefs if p["concept"] == c)
    return "|".join(vals) or "none"


def fmt(prefs):
    return "; ".join("/".join(pref_key(p)) for p in prefs) or "none"


def cmd_agree(args):
    keyrecs = read_jsonl(ANNOT / "sample_key.jsonl")
    key = {r["id"]: r for r in keyrecs}
    A = read_done(ANNOT / "annotator_A_done.csv", key)
    B = read_done(ANNOT / "annotator_B_done.csv", key)
    ids = [i for i in key if i in A and i in B]
    if not ids:
        sys.exit("No messages are labeled in both files.")
    K = {i: key[i]["preferences"] for i in ids}

    lines = ["# Annotation agreement", "", f"Messages labeled by both annotators: {len(ids)}", "",
             "## Which preferences each message holds", "",
             "| Concept | A vs B agreement | Kappa A vs B | A vs key | B vs key |", "|---|---|---|---|---|"]
    for c in ALL_CONCEPTS:
        a = [concept_label(A[i], c) for i in ids]
        b = [concept_label(B[i], c) for i in ids]
        g = [concept_label(K[i], c) for i in ids]
        agree = sum(x == y for x, y in zip(a, b)) / len(ids)
        lines.append(f"| {c} | {agree:.0%} | {kappa(a, b):.2f} | "
                     f"{sum(x == y for x, y in zip(a, g)) / len(ids):.0%} | "
                     f"{sum(x == y for x, y in zip(b, g)) / len(ids):.0%} |")

    pairs = [(x, y) for i in ids for x, y in match(A[i], B[i])]
    lines += ["", f"## Scope, duration and evidence (on the {len(pairs)} preferences both annotators found)", "",
              "| Field | A vs B agreement | Kappa A vs B |", "|---|---|---|"]
    for f in ("scope", "duration", "scope_basis", "duration_basis"):
        a, b = [x[f] for x, _ in pairs], [y[f] for _, y in pairs]
        agree = sum(x == y for x, y in zip(a, b)) / max(1, len(pairs))
        lines.append(f"| {f} | {agree:.0%} | {kappa(a, b):.2f} |")
    lines += ["", "| Evidence | Average word overlap A vs B |", "|---|---|"]
    for f in ("value_words", "scope_words", "duration_words"):
        ov = [word_overlap(x[f], y[f]) for x, y in pairs]
        lines.append(f"| {f} | {sum(ov) / max(1, len(ov)):.2f} |")

    exact_a = sum(sorted(map(pref_key, A[i])) == sorted(map(pref_key, K[i])) for i in ids)
    exact_b = sum(sorted(map(pref_key, B[i])) == sorted(map(pref_key, K[i])) for i in ids)
    lines += ["", f"Messages where A matched the key exactly: {exact_a} of {len(ids)}",
              f"Messages where B matched the key exactly: {exact_b} of {len(ids)}"]

    dis = []
    for i in ids:
        ka, kb, kk = (sorted(map(pref_key, X[i])) for X in (A, B, K))
        if not (ka == kb == kk):
            dis.append({"id": i, "text": key[i]["text"], "task_context": key[i]["task_context"],
                        "likely_wrong_key": "yes" if ka == kb != kk else "",
                        "key": fmt(K[i]), "A": fmt(A[i]), "B": fmt(B[i]), "decision": ""})
    write_csv(ANNOT / "disagreements.csv", dis,
              ["id", "text", "task_context", "likely_wrong_key", "key", "A", "B", "decision"])
    wrong_key = sum(1 for d in dis if d["likely_wrong_key"])
    lines += [f"Messages with any disagreement: {len(dis)} (see disagreements.csv)",
              f"Messages where both annotators agree with each other but not the key: {wrong_key}",
              "  -> check these first: the template or paraphrase may carry a wrong label."]
    report = "\n".join(lines) + "\n"
    (ANNOT / "agreement_report.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=150)
    sub.add_parser("agree")
    args = ap.parse_args()
    {"sample": cmd_sample, "agree": cmd_agree}[args.cmd](args)


if __name__ == "__main__":
    main()
