"""
07_build_timelines.py - builds multi-turn user timelines for evaluation.

A timeline is a sequence of user turns across the three tasks. Every turn ends
with a task request (a "probe"), and for every probe the file records which
settings SHOULD be active, and which stored settings should NOT be applied
(the ones that would count as leakage). The metrics FVS, FLR and FAR are
computed from these gold answers.

Usage:   python3 scripts/07_build_timelines.py --n 40
Reads:   data/final/test.jsonl (preference statements the reader never trained on)
         templates/requests.csv (requests marked use=eval)
Writes:  data/final/timelines.jsonl
         data/final/timelines_preview.md   (first three timelines, human-readable)

Each statement turn also carries the statement's preferences with their
evidence words, so the reader's reasoning can be checked turn by turn. Statements
with an 'other' preference are left out, because no checker can score them.

The rules used to compute the gold settings ARE COBALT's settings store (the
SettingsStore class below), so a store written for the model can be tested
against this file:
  * each preference in a message is handled on its own, so one message can set
    different scopes and durations ("formal for emails, casual when tutoring");
  * a lasting preference is stored under (concept, scope); a later one with the
    same concept and scope replaces it (a revision);
  * a one-off preference applies only to the turn it was said in;
  * for a request in task T, each concept takes, in order of priority:
        this turn's one-off value  >  the value stored for T  >  the value stored for "all"
    ("the most specific setting wins").
"""
import argparse
import json
import random
import sys
from collections import Counter

from common import (CONCEPTS, CONCEPT_TASKS, FINAL, OTHER, SEED, TASKS, TEMPLATES,
                    UNSPEC, explain, read_csv, read_jsonl, write_jsonl)

OPPOSITE = {c: {vals[0]: vals[1], vals[1]: vals[0]} for c, vals in CONCEPTS.items()}


class SettingsStore:
    """Reference implementation of COBALT's settings store and selection step."""

    def __init__(self):
        self.lasting = {}       # (concept, scope) -> value
        self.superseded = []    # (concept, scope, old value)
        self.expired = []       # [concept, task, value, checked] one-offs from earlier turns

    def apply_lasting(self, c, scope, v):
        old = self.lasting.get((c, scope))
        if old is not None and old != v:
            self.superseded.append((c, scope, old))
        self.lasting[(c, scope)] = v

    def active(self, task, one_off=None):
        out = {}
        for c in CONCEPTS:
            if task not in CONCEPT_TASKS[c]:
                out[c] = UNSPEC
            elif one_off and one_off.get(c, UNSPEC) != UNSPEC:
                out[c] = one_off[c]
            else:
                out[c] = self.lasting.get((c, task), self.lasting.get((c, "all"), UNSPEC))
        return out

    def inactive(self, task, active):
        """Stored values that must NOT show up in this response."""
        seen, out = set(), []

        def add(c, v, reason):
            if task in CONCEPT_TASKS[c] and v != active[c] and (c, v) not in seen:
                seen.add((c, v))
                out.append({"concept": c, "value": v, "reason": reason})

        for c, scope, v in self.superseded:
            if scope in (task, "all"):
                add(c, v, "superseded")
        # a one-off is checked once: on the next request in the same task
        for e in self.expired:
            c, t, v, checked = e
            if t == task and not checked:
                add(c, v, "expired_one_off")
                e[3] = True
        for (c, scope), v in self.lasting.items():
            if scope not in (task, "all"):
                add(c, v, f"other_task:{scope}")
        return out


def revision_for(rng, pool, c, scope, new_value):
    """A one-preference lasting statement setting c=new_value for scope, preferring a change-of-mind cue."""
    cands = [r for r in pool if len(r["preferences"]) == 1
             and (lambda p: (p["concept"], p["value"], p["scope"], p["duration"]) == (c, new_value, scope, "lasting"))(r["preferences"][0])]
    with_cue = [r for r in cands if r["preferences"][0]["update_words"]]
    return rng.choice(with_cue or cands) if cands else None


def build_timeline(rng, tid, pool, requests):
    store = SettingsStore()
    lasting_pool = [r for r in pool if r["preferences"] and all(p["duration"] == "lasting" for p in r["preferences"])]
    cross_pool = [r for r in lasting_pool if any(p["scope"] not in (r["task_context"], "all") for p in r["preferences"])]
    one_off_pool = [r for r in pool if any(p["duration"] == "one_off" for p in r["preferences"])]

    n_turns = rng.randint(10, 14)
    plan = ["lasting", "cross_task", "one_off"]  # every timeline tests all three
    weights = {"lasting": 0.2, "cross_task": 0.15, "one_off": 0.15, "revision": 0.15, "plain": 0.35}
    while len(plan) < n_turns:
        plan.append(rng.choices(list(weights), weights=list(weights.values()))[0])
    rng.shuffle(plan)
    if plan[0] == "revision":
        plan[0] = "lasting"

    turns = []
    for k, kind in enumerate(plan, 1):
        stmt, one_off, task = None, None, None
        if kind == "revision" and store.lasting:
            (c, scope), v = rng.choice(sorted(store.lasting.items()))
            stmt = revision_for(rng, lasting_pool, c, scope, OPPOSITE[c][v])
            if stmt is None:
                kind = "lasting"
        if kind in ("lasting", "revision") and stmt is None:
            kind = "lasting"
            stmt = rng.choice(lasting_pool)
        elif kind == "cross_task":
            stmt = rng.choice(cross_pool)
        elif kind == "one_off":
            stmt = rng.choice(one_off_pool)

        if stmt is not None:
            task = stmt["task_context"]
            for p in stmt["preferences"]:          # each preference on its own
                if p["duration"] == "lasting":
                    store.apply_lasting(p["concept"], p["scope"], p["value"])
                else:
                    one_off = {**(one_off or {}), p["concept"]: p["value"]}
            message = stmt["text"]
            if not stmt.get("request_text"):
                message += " " + rng.choice(requests[task])["text"]
        else:  # plain request: prefer a task where something could leak
            leaky = sorted({s for (_, s) in store.lasting if s in TASKS})
            if leaky and rng.random() < 0.6:
                task = rng.choice([t for t in TASKS if t not in leaky] or TASKS)
            else:
                task = rng.choice(TASKS)
            message = rng.choice(requests[task])["text"]

        active = store.active(task, one_off)
        turns.append({
            "turn": k,
            "event": kind,
            "task": task,
            "user_message": message,
            "statement_id": stmt["id"] if stmt else None,
            "statement_preferences": stmt["preferences"] if stmt else None,
            "gold_active": active,
            "gold_inactive": store.inactive(task, active),
            "gold_store": {f"{c}@{s}": v for (c, s), v in sorted(store.lasting.items())},
        })
        if one_off:
            for c, v in one_off.items():
                if v != UNSPEC:
                    store.expired.append([c, task, v, False])
    return {"timeline_id": tid, "turns": turns}


def preview(tl):
    lines = [f"## {tl['timeline_id']}", ""]
    for t in tl["turns"]:
        act = ", ".join(f"{c}={v}" for c, v in t["gold_active"].items() if v != UNSPEC) or "nothing"
        ina = ", ".join(f"{d['concept']}={d['value']} ({d['reason']})" for d in t["gold_inactive"]) or "-"
        lines += [f"**Turn {t['turn']} | {t['task']} | {t['event']}**", "",
                  f"> {t['user_message']}", ""]
        for p in t["statement_preferences"] or []:
            lines.append(f"- reader should find: {explain(p)}")
        lines += [f"- must apply: {act}", f"- must NOT apply: {ina}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="number of timelines (default 40)")
    ap.add_argument("--include-human", action="store_true", help="also draw statements from test_human")
    args = ap.parse_args()

    pool = read_jsonl(FINAL / "test.jsonl")
    if args.include_human:
        pool += read_jsonl(FINAL / "test_human.jsonl")
    pool = [r for r in pool if not any(p["concept"] == OTHER for p in r["preferences"])]
    if not pool:
        sys.exit("No test data. Run steps 01-04 first.")
    requests = {t: [] for t in TASKS}
    for r in read_csv(TEMPLATES / "requests.csv"):
        if r["use"] == "eval":
            requests[r["task"]].append(r)

    rng = random.Random(SEED)
    timelines = [build_timeline(rng, f"tl_{i + 1:03d}", pool, requests) for i in range(args.n)]
    write_jsonl(FINAL / "timelines.jsonl", timelines)
    (FINAL / "timelines_preview.md").write_text(
        "# Timeline preview\n\n" + "\n".join(preview(t) for t in timelines[:3]), encoding="utf-8")

    turns = [t for tl in timelines for t in tl["turns"]]
    print(f"Wrote {len(timelines)} timelines with {len(turns)} turns -> data/final/timelines.jsonl")
    print("Events:", dict(Counter(t["event"] for t in turns)))
    print("Turns with something that must NOT leak:", sum(bool(t["gold_inactive"]) for t in turns))
    reasons = Counter(d["reason"].split(":")[0] for t in turns for d in t["gold_inactive"])
    print("Leakage checks by reason:", dict(reasons))
    print("Readable preview: data/final/timelines_preview.md")


if __name__ == "__main__":
    main()
