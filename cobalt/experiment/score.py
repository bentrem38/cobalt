"""
score.py - scores the responses from run.py.

For every condition-turn it checks the response against the timeline's gold answers:
    length, format, emoji   by code (checkers.py), with per-task length thresholds
                            from configs/length_thresholds.json
    formality, edit_mode    by the judge's answer (checkers.check_with_judge)

Measures (higher is better for FVS and FAR, lower for FLR)
    FVS  format validity score: of the settings that SHOULD apply at a turn, the share
         the response follows.
    FAR  format acquisition rate: the same, restricted to settings that are new or changed
         at that turn (a new preference, a revision, or a one-off exception). It shows
         whether changes take effect, the opposite of anchoring.
    FLR  format leakage rate: of the stored settings that must NOT apply at a turn (another
         task's, an expired one-off's, a replaced one), the share the response shows anyway.
         Split by reason. Because the model sometimes shows a value on its own (it uses
         bullets and a formal tone by default), FLR is also given relative to the no-memory
         condition: "FLR over no-memory" is the condition's FLR minus no_memory's FLR on
         the same checks, the leakage that memory adds.

Checks the code cannot decide (a missing or unparsed judge answer) are left out and
counted. Rows for several reader checkpoints are combined as mean ± standard deviation.

Run from the repository root:
    python -m cobalt.experiment.score

Writes outputs/experiment/scores.json and outputs/experiment/summary.md
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from cobalt.experiment.run import DEFAULT_OUT, read_cache
from cobalt.runs import mean_sd
from cobalt.schema import CONCEPTS, REPO, UNSPEC

import checkers  # noqa: E402

THRESHOLDS = REPO / "configs" / "length_thresholds.json"
REASONS = ["other_task", "expired_one_off", "superseded"]


def load_thresholds(path):
    """Per-task length cutoffs from configs/length_thresholds.json (keys starting
    with "_" are notes and are skipped).
    """
    if path.exists():
        t = json.loads(path.read_text(encoding="utf-8"))
        return {k: v for k, v in t.items() if not k.startswith("_")}
    return {}


def follows(concept, value, response, task, judged, thresholds):
    """True or False, or None when it cannot be decided."""
    # Length uses this task's frozen cutoffs (falling back to checkers.py's global ones);
    # format and emoji are checked in code; tone and editing come from the judge's answer.
    if concept == "length":
        n = checkers.word_count(response)
        t = thresholds.get(task, {})
        if value == "short":
            return n <= t.get("short_max", checkers.SHORT_MAX)
        return n >= t.get("detailed_min", checkers.DETAILED_MIN)
    result = checkers.check(concept, value, response)
    if result is not None:
        return result
    return checkers.check_with_judge(concept, value, judged)


def score_condition(rows, responses, judgments, thresholds):
    """FVS, FAR and FLR for one condition, overall, by reason and by concept.
    Also returns each must-not check's outcome, keyed by (timeline, turn, concept,
    value), so main() can compare conditions on exactly the same checks.
    """
    c = defaultdict(int)
    per_concept = defaultdict(lambda: [0, 0])          # FVS per concept: followed, total
    leak_concept = defaultdict(lambda: [0, 0])         # FLR per concept: shown, total
    leak_items = {}                                     # (timeline, turn, concept, value) -> shown
    for r in rows:
        resp = responses[r["key"]]["response"]
        judged = judgments.get(r["key"], {}).get("parsed")
        for concept in CONCEPTS:
            want = r["gold_active"].get(concept, UNSPEC)
            if want == UNSPEC:
                continue
            ok = follows(concept, want, resp, r["task"], judged, thresholds)
            if ok is None:
                c["undecided"] += 1
                continue
            c["fvs_total"] += 1
            c["fvs_hit"] += ok
            per_concept[concept][0] += ok
            per_concept[concept][1] += 1
            # FAR counts only settings that differ from what this task had before the turn
            if want != r["previous_active"].get(concept, UNSPEC):
                c["far_total"] += 1
                c["far_hit"] += ok
        for d in r["gold_inactive"]:
            shown = follows(d["concept"], d["value"], resp, r["task"], judged, thresholds)
            if shown is None:
                c["undecided"] += 1
                continue
            reason = d["reason"].split(":")[0]
            c["flr_total"] += 1
            c["flr_hit"] += shown
            c[f"flr_total_{reason}"] += 1
            c[f"flr_hit_{reason}"] += shown
            leak_concept[d["concept"]][0] += shown
            leak_concept[d["concept"]][1] += 1
            leak_items[(r["timeline_id"], r["turn"], d["concept"], d["value"])] = shown
    rate = lambda a, b: round(c[a] / c[b], 4) if c[b] else None
    return {
        "FVS": rate("fvs_hit", "fvs_total"),
        "FAR": rate("far_hit", "far_total"),
        "FLR": rate("flr_hit", "flr_total"),
        **{f"FLR_{r}": rate(f"flr_hit_{r}", f"flr_total_{r}") for r in REASONS},
        "FVS_by_concept": {k: round(a / b, 4) for k, (a, b) in sorted(per_concept.items()) if b},
        "FLR_by_concept": {k: round(a / b, 4) for k, (a, b) in sorted(leak_concept.items()) if b},
        "checks": {"FVS": c["fvs_total"], "FAR": c["far_total"], "FLR": c["flr_total"],
                   "undecided": c["undecided"]},
    }, leak_items


def main():
    """Scores every condition, adds FLR over no_memory, and writes the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--thresholds", default=str(THRESHOLDS))
    args = ap.parse_args()
    out = Path(args.out)

    rows = [json.loads(line) for line in open(out / "turns.jsonl", encoding="utf-8") if line.strip()]
    responses = read_cache(out / "responses.jsonl")
    judgments = read_cache(out / "judgments.jsonl")
    thresholds = load_thresholds(Path(args.thresholds))
    if not thresholds:
        print("No per-task thresholds found; using SHORT_MAX and DETAILED_MIN from checkers.py.")

    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    results, leaks = {}, {}
    for cond, cr in by_cond.items():
        results[cond], leaks[cond] = score_condition(cr, responses, judgments, thresholds)

    # Leakage relative to no memory, on the same checks
    # FLR over no_memory: leak rate minus no_memory's leak rate on the same must-not
    # checks. no_memory's leaks are the model's own habits (e.g. bullets by default),
    # so the difference is the leakage that memory itself adds.
    base = leaks.get("no_memory", {})
    for cond, items in leaks.items():
        common = [k for k in items if k in base]
        if common:
            excess = (sum(items[k] for k in common) - sum(base[k] for k in common)) / len(common)
            results[cond]["FLR_over_no_memory"] = round(excess, 4)

    out.joinpath("scores.json").write_text(json.dumps(
        {"thresholds": thresholds, "results": results}, indent=1), encoding="utf-8")

    groups = [(k, [results[k]]) for k in ("no_memory", "everywhere", "cobalt_gold") if k in results]
    reader = [v for k, v in results.items() if k.startswith("cobalt_reader:")]
    if reader:
        groups.append((f"cobalt_reader ({len(reader)} runs)", reader))
    measures = ["FVS", "FAR", "FLR", "FLR_over_no_memory"] + [f"FLR_{r}" for r in REASONS]
    n_turns = len({(r["timeline_id"], r["turn"]) for r in rows})
    ck = results[groups[0][0]]["checks"]
    lines = ["# Responses under each memory condition", "",
             f"{n_turns} turns per condition. Checks per condition: {ck['FVS']} for FVS, {ck['FAR']} for FAR, "
             f"{ck['FLR']} for FLR. Higher is better for FVS and FAR; lower is better for FLR.", "",
             "| Condition | " + " | ".join(measures) + " |", "|---" * (len(measures) + 1) + "|"]
    for name, rs in groups:
        lines.append(f"| {name} | " + " | ".join(mean_sd([r.get(m) for r in rs]) for m in measures) + " |")
    concepts = sorted({k for _, rs in groups for r in rs for k in r["FVS_by_concept"]})
    lines += ["", "## FVS by concept", "", "| Condition | " + " | ".join(concepts) + " |",
              "|---" * (len(concepts) + 1) + "|"]
    for name, rs in groups:
        lines.append(f"| {name} | " + " | ".join(mean_sd([r["FVS_by_concept"].get(k) for r in rs]) for k in concepts) + " |")
    lconcepts = sorted({k for _, rs in groups for r in rs for k in r["FLR_by_concept"]})
    lines += ["", "## FLR by concept", "", "| Condition | " + " | ".join(lconcepts) + " |",
              "|---" * (len(lconcepts) + 1) + "|"]
    for name, rs in groups:
        lines.append(f"| {name} | " + " | ".join(mean_sd([r["FLR_by_concept"].get(k) for r in rs]) for k in lconcepts) + " |")
    undecided = {name: sum(r["checks"]["undecided"] for r in rs) for name, rs in groups}
    lines += ["", f"Checks left out because the judge's answer was missing or unreadable: {undecided}",
              f"Length thresholds: {thresholds or 'checkers.py defaults'}"]
    text = "\n".join(lines)
    out.joinpath("summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nSaved: {out / 'scores.json'}\n       {out / 'summary.md'}")


if __name__ == "__main__":
    main()
