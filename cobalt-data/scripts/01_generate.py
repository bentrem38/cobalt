"""
01_generate.py - builds labeled messages, with their reasoning, from the template CSVs.

Usage:   python3 scripts/01_generate.py
Writes:  data/raw/template_items.jsonl  (one labeled message per line)

How it works
------------
Each message is assembled from slots, for example
    [cue] [scope phrase], [preference phrase], but [scope phrase], [preference phrase]. [request]
    "From now on, for my emails, keep it formal, but when you're tutoring me, be casual."

To avoid one fixed sentence shape, the generator also varies the order: in some
messages the request comes first ("Can you explain X? Also, keep it brief."), the
scope phrase comes after the preference ("keep it brief for my emails"), or the
time cue comes at the end ("... from now on").

Because the generator chooses every slot, it knows exactly which words set each
preference's value, scope and duration. Those words are stored as evidence with
every preference, so the labels AND the reasoning behind them are correct by
construction. No language model is involved here.

Kinds of message:
  single     one preference                       "Going forward, keep it brief."
  pair       two preferences, one scope           "For my emails, keep it brief, and no emojis."
  contrast   one concept, two values, two scopes  "For everything, keep it short, but when you're
                                                   tutoring me, go into depth."
  override   a lasting setting plus a one-off     "From now on, for tutoring, keep it short, but
             exception for this message            just this once, give me a detailed answer."
  mixed      two concepts with different scopes   "For everything, avoid emojis, and for my emails,
                                                   keep it formal."
  negative   no preference (style words as content, or plain requests)

The labeling rules are written out at the top of common.py.
The split (train, validation or test) is decided by the preference phrase family (the
'split' column of templates/preference_phrases.csv), so the test set contains
phrasings the reader never saw in training. Each family gets its own random
seed, so adding template rows never changes messages made from existing rows.
"""
import hashlib
import random
import sys
from collections import Counter, defaultdict

from common import (ALL_CONCEPTS, CONCEPTS, CONCEPT_TASKS, OTHER, PREF_FIELDS, RAW,
                    SEED, TASKS, TEMPLATES, WORD_FIELDS, check_record, end_punct,
                    exact_words, find_words, make_id, norm, read_csv, sentence_case,
                    write_jsonl)

ITEMS_PER_FAMILY = 60        # single-preference messages per phrase family
ITEMS_PER_OTHER_FAMILY = 30  # fewer for "other" phrases (they are not scored later)
PAIRS_PER_FAMILY = 2         # each family is combined with this many other families
ITEMS_PER_PAIR = 6           # two-preference messages per pair
CONTRAST_PER_FAMILY = 5      # same concept, opposite values, two scopes
OVERRIDE_PER_FAMILY = 4      # lasting setting plus a one-off exception
MIXED_PER_FAMILY = 3         # two concepts, two different scopes
REQUEST_PROB = 0.5           # chance a preference message also carries a task request
OPENER_PROB = 0.1            # chance of a greeting at the start
REQUEST_FIRST_PROB = 0.3     # chance the task request comes before the preference
ALSO_PROB = 0.4              # when the request comes first, chance of "Also, ..." before the preference
SCOPE_AFTER_PROB = 0.3       # chance the scope phrase follows the preference ("keep it brief for my emails")
CUE_END_PROB = 0.3           # chance the time cue moves to the end ("keep it brief from now on")
# time cues that still read naturally at the end of a sentence
CUE_END_OK = {"from now on", "going forward", "from here on out", "from this point on", "in the future",
              "starting today", "just this once", "this time", "only for this one", "right now",
              "for this one only"}


def rng_for(*parts):
    """A random generator seeded by content, so output is stable across runs."""
    h = hashlib.sha1("||".join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(h[:12], 16) ^ SEED)


def cue_words(cue):
    """The evidence part of a cue: 'From now on,' -> 'From now on'."""
    if cue is None:
        return ""
    w = cue.strip()
    if w.endswith(", so"):
        w = w[:-4]
    return w.rstrip(" ,:.")


def lower_first(s):
    return s if s.startswith(("I ", "I'm", "I’m")) else s[:1].lower() + s[1:]


# ---------------------------------------------------------------------------
# Load and check the templates
# ---------------------------------------------------------------------------
def load_templates():
    errors = []
    prefs = read_csv(TEMPLATES / "preference_phrases.csv")
    seen = set()
    for n, row in enumerate(prefs, 2):  # row 1 is the header
        c, v = row.get("concept"), row.get("value")
        if c not in ALL_CONCEPTS:
            errors.append(f"preference_phrases.csv row {n}: unknown concept '{c}' (use one of {ALL_CONCEPTS})")
        elif c != OTHER and v not in CONCEPTS[c]:
            errors.append(f"preference_phrases.csv row {n}: '{v}' is not a value of {c} {CONCEPTS[c]}")
        elif c == OTHER and not v:
            errors.append(f"preference_phrases.csv row {n}: an 'other' row needs a short description as its value")
        if row.get("split") not in ("train", "val", "test"):
            errors.append(f"preference_phrases.csv row {n}: split must be train, val or test")
        if not row.get("phrase"):
            errors.append(f"preference_phrases.csv row {n}: empty phrase")
        if row.get("family_id") in seen:
            errors.append(f"preference_phrases.csv row {n}: duplicate family_id {row.get('family_id')}")
        seen.add(row.get("family_id"))

    scopes = defaultdict(list)
    for n, row in enumerate(read_csv(TEMPLATES / "scope_phrases.csv"), 2):
        if row["scope_mention"] not in ("explicit_task", "explicit_all", "explicit_instance"):
            errors.append(f"scope_phrases.csv row {n}: bad scope_mention")
        scopes[(row["scope_mention"], row["task"])].append(row["phrase"])

    cues = defaultdict(list)
    for row in read_csv(TEMPLATES / "duration_cues.csv"):
        cues[row["kind"]].append(row["cue"])

    requests = defaultdict(list)
    for n, row in enumerate(read_csv(TEMPLATES / "requests.csv"), 2):
        if row["task"] not in TASKS or row["use"] not in ("train", "eval"):
            errors.append(f"requests.csv row {n}: task must be one of {TASKS}, use train or eval")
        if row["use"] == "train":   # eval requests are kept for the timelines only
            requests[row["task"]].append(row)

    negatives = read_csv(TEMPLATES / "negatives.csv")
    for n, row in enumerate(negatives, 2):
        if row["task_context"] not in TASKS or row["split"] not in ("train", "val", "test"):
            errors.append(f"negatives.csv row {n}: bad task_context or split")

    for key in [("explicit_all", "all")] + [(m, t) for m in ("explicit_task", "explicit_instance") for t in TASKS]:
        if not scopes[key]:
            errors.append(f"scope_phrases.csv has no rows for {key}")
    for kind in ("lasting", "one_off", "update", "opener", "closer"):
        if not cues[kind]:
            errors.append(f"duration_cues.csv has no rows of kind '{kind}'")

    if errors:
        print("\n".join(errors))
        sys.exit(f"\n{len(errors)} template problem(s). Fix the CSV rows above and rerun.")
    return prefs, scopes, cues, requests, negatives


# ---------------------------------------------------------------------------
# Assemble a message and its evidence
# ---------------------------------------------------------------------------
def pref(row, scope, duration, scope_basis, duration_basis, scope_words="", duration_words="", update_words=""):
    return {"concept": row["concept"], "value": row["value"], "value_words": row["phrase"],
            "scope": scope, "scope_words": scope_words or "", "scope_basis": scope_basis,
            "duration": duration, "duration_words": duration_words or "",
            "duration_basis": duration_basis, "update_words": update_words or ""}


def build_text(clauses, opener=None, update=None, request=None, request_first=False, also=False):
    """Assembles a message. clauses: list of (joiner, cue, scope_phrase, preference_text) or
    (joiner, cue, scope_phrase, preference_text, scope_after, cue_end); joiner is None for the
    first clause. Returns (text, start): start is where the preference part begins."""
    sentence = ""
    for clause in clauses:
        joiner, cue, scope_phrase, pref_text = clause[:4]
        scope_after, cue_end = (clause[4], clause[5]) if len(clause) > 4 else (False, False)
        body = pref_text
        if scope_phrase:
            body = f"{body} {lower_first(scope_phrase)}" if scope_after else f"{scope_phrase}, {body}"
        if cue and cue_end:
            body = f"{body} {lower_first(cue_words(cue))}"
        elif cue:
            body = f"{cue if joiner is None else lower_first(cue)} {body}"
        sentence += body if joiner is None else f"{joiner}{body}"
    sentence = end_punct(sentence_case(sentence))
    req = request["text"] if request else None
    if request_first and req:
        if also and not update:
            sentence = "Also, " + lower_first(sentence)
        before = [p for p in (opener, lower_first(req) if opener and opener.endswith(",") else req) if p]
        after = [p for p in (update, sentence) if p]
        return " ".join(before + after), len(" ".join(before)) + 1
    if opener and opener.endswith(",") and not update:
        sentence = lower_first(sentence)   # "Hey, from now on ..."
    parts = [p for p in (opener, update, sentence, req) if p]
    return " ".join(parts), 0


def compose(rng, clauses, opener, update, request, prefs):
    """Builds the message, putting the request first in some messages. Falls back to the
    usual order when an evidence phrase would also match words inside the request."""
    request_first = request is not None and rng.random() < REQUEST_FIRST_PROB
    also = rng.random() < ALSO_PROB
    if request_first:
        text, start = build_text(clauses, opener, update, request, True, also)
        spans = [find_words(text, p[f]) for p in prefs for f in WORD_FIELDS if p[f]]
        if all(sp is not None and sp[0] >= start for sp in spans):
            return text
    return build_text(clauses, opener, update, request)[0]


def single_clause(rng, cue, scope_phrase, pref_text):
    """One clause with the scope phrase and the time cue in varied positions."""
    scope_after = bool(scope_phrase) and rng.random() < SCOPE_AFTER_PROB
    cue_end = bool(cue) and cue_words(cue).lower() in CUE_END_OK and rng.random() < CUE_END_PROB
    return (None, cue, scope_phrase, pref_text, scope_after, cue_end)


def finish(text, task_context, prefs, family_rows, kind, request):
    """Replaces every evidence phrase with the exact words found in the final text."""
    for p in prefs:
        for f in WORD_FIELDS:
            if p[f]:
                found = exact_words(text, p[f])
                if not found:
                    sys.exit(f"Generator bug: evidence {p[f]!r} not found in {text!r}")
                p[f] = found
    return {
        "id": make_id("t", text, task_context),
        "text": text,
        "task_context": task_context,
        "preferences": [{k: p[k] for k in PREF_FIELDS} for p in prefs],
        "has_preference": True,
        "source": "template",
        "template_family": "+".join(r["family_id"] for r in family_rows),
        "split": family_rows[0]["split"],
        "kind": kind,
        "request_id": request["request_id"] if request else None,
        "request_text": request["text"] if request else None,
    }


def extras(rng, cues, lasting, requests, task_context, force_request=False):
    update = rng.choice(cues["update"]) if lasting and rng.random() < 0.15 else None
    opener = rng.choice(cues["opener"]) if (not update and rng.random() < OPENER_PROB) else None
    request = rng.choice(requests[task_context]) if (force_request or rng.random() < REQUEST_PROB) else None
    return update, opener, request


def allowed_tasks(rows):
    return sorted(set.intersection(*(CONCEPT_TASKS[r["concept"]] for r in rows)))


def make_item(rng, family_rows, scopes, cues, requests):
    """single or pair: one or two preferences sharing one scope and one duration."""
    allowed = allowed_tasks(family_rows)
    mention = rng.choices(["explicit_task", "explicit_all", "explicit_instance", "implicit"],
                          weights=[0.35, 0.15, 0.15, 0.35])[0]
    if mention == "explicit_all" and set(allowed) != set(TASKS):
        mention = "explicit_task"  # e.g. edit_mode cannot apply to every task

    cue = scope_phrase = None
    if mention == "explicit_task":
        scope = rng.choice(allowed)
        duration, sb = "lasting", "named_task"
        cue = rng.choice(cues["lasting"]) if rng.random() < 0.6 else None
        others = [t for t in TASKS if t != scope]
        task_context = scope if rng.random() < 0.7 else rng.choice(others)  # 30% said during another task
        scope_phrase = rng.choice(scopes[("explicit_task", scope)])
        db = "lasting_cue" if cue else "named_scope"
    elif mention == "explicit_all":
        scope, duration, sb = "all", "lasting", "named_all"
        cue = rng.choice(cues["lasting"]) if rng.random() < 0.5 else None
        task_context = rng.choice(allowed)
        scope_phrase = rng.choice(scopes[("explicit_all", "all")])
        db = "lasting_cue" if cue else "named_scope"
    elif mention == "explicit_instance":
        task_context = scope = rng.choice(allowed)
        duration, sb = "one_off", "this_instance"
        cue = rng.choice(cues["one_off"]) if rng.random() < 0.5 else None
        scope_phrase = rng.choice(scopes[("explicit_instance", scope)])
        db = "one_off_cue" if cue else "this_instance"
    else:  # no scope words: it applies to the current task
        task_context = scope = rng.choice(allowed)
        sb = "current_task"
        if rng.random() < 0.5:
            duration = "one_off"
            cue = rng.choice(cues["one_off"]) if rng.random() < 0.6 else None
            db = "one_off_cue" if cue else "current_message"
        else:
            duration, db = "lasting", "lasting_cue"
            cue = rng.choice(cues["lasting"])  # a lasting cue is required here

    update, opener, request = extras(rng, cues, duration == "lasting", requests, task_context,
                                     force_request=(mention == "explicit_instance"))
    pref_text = ", and ".join(r["phrase"] for r in family_rows)
    prefs = [pref(r, scope, duration, sb, db, scope_phrase, cue_words(cue), cue_words(update))
             for r in family_rows]
    text = compose(rng, [single_clause(rng, cue, scope_phrase, pref_text)], opener, update, request, prefs)
    return finish(text, task_context, prefs, family_rows, "single" if len(family_rows) == 1 else "pair", request)


def make_contrast(rng, r1, r2, scopes, cues, requests):
    """Same concept, opposite values, two different scopes (an 'all' scope goes first)."""
    options = [s for s in TASKS + ["all"] if s == "all" or s in CONCEPT_TASKS[r1["concept"]]]
    s1, s2 = rng.sample(options, 2)
    if s2 == "all":
        s1, s2 = s2, s1
    cue = rng.choice(cues["lasting"]) if rng.random() < 0.5 else None
    task_context = rng.choice(TASKS)
    p1 = rng.choice(scopes[("explicit_all", "all")] if s1 == "all" else scopes[("explicit_task", s1)])
    p2 = rng.choice(scopes[("explicit_task", s2)])
    update, opener, request = extras(rng, cues, True, requests, task_context)
    db = "lasting_cue" if cue else "named_scope"
    prefs = [pref(r1, s1, "lasting", "named_all" if s1 == "all" else "named_task", db, p1, cue_words(cue), cue_words(update)),
             pref(r2, s2, "lasting", "named_task", db, p2, cue_words(cue), cue_words(update))]
    text = compose(rng, [(None, cue, p1, r1["phrase"]), (", but ", None, p2, r2["phrase"])],
                   opener, update, request, prefs)
    return finish(text, task_context, prefs, [r1, r2], "contrast", request)


def make_override(rng, r1, r2, scopes, cues, requests):
    """A lasting setting, then a one-off exception for this message only."""
    allowed = sorted(CONCEPT_TASKS[r1["concept"]])
    task_context = rng.choice(allowed)
    use_all = set(allowed) == set(TASKS) and rng.random() < 0.4
    s1 = "all" if use_all else task_context
    p1 = rng.choice(scopes[("explicit_all", "all")] if use_all else scopes[("explicit_task", task_context)])
    cue1 = rng.choice(cues["lasting"]) if rng.random() < 0.6 else None
    cue2 = rng.choice(cues["one_off"])
    # no change-of-mind cue here: the exception already plays against the setting
    update, opener, request = extras(rng, cues, False, requests, task_context, force_request=True)
    prefs = [pref(r1, s1, "lasting", "named_all" if use_all else "named_task",
                  "lasting_cue" if cue1 else "named_scope", p1, cue_words(cue1), cue_words(update)),
             pref(r2, task_context, "one_off", "current_task", "one_off_cue", "", cue_words(cue2))]
    text = compose(rng, [(None, cue1, p1, r1["phrase"]), (", but ", cue2, None, r2["phrase"])],
                   opener, update, request, prefs)
    return finish(text, task_context, prefs, [r1, r2], "override", request)


def make_mixed(rng, r1, r2, scopes, cues, requests):
    """Two different concepts, each with its own scope."""
    def options(r):
        return (["all"] if CONCEPT_TASKS[r["concept"]] == set(TASKS) else []) + sorted(CONCEPT_TASKS[r["concept"]])
    s1 = rng.choice(options(r1))
    rest = [s for s in options(r2) if s != s1 and s != "all"]
    if not rest:
        return None
    s2 = rng.choice(rest)
    cue = rng.choice(cues["lasting"]) if rng.random() < 0.5 else None
    task_context = rng.choice(TASKS)
    p1 = rng.choice(scopes[("explicit_all", "all")] if s1 == "all" else scopes[("explicit_task", s1)])
    p2 = rng.choice(scopes[("explicit_task", s2)])
    update, opener, request = extras(rng, cues, True, requests, task_context)
    db = "lasting_cue" if cue else "named_scope"
    prefs = [pref(r1, s1, "lasting", "named_all" if s1 == "all" else "named_task", db, p1, cue_words(cue), cue_words(update)),
             pref(r2, s2, "lasting", "named_task", db, p2, cue_words(cue), cue_words(update))]
    text = compose(rng, [(None, cue, p1, r1["phrase"]), (", and ", None, p2, r2["phrase"])],
                   opener, update, request, prefs)
    return finish(text, task_context, prefs, [r1, r2], "mixed", request)


def make_negative(text, task_context, family, split, request=None):
    return {
        "id": make_id("n", text, task_context),
        "text": text,
        "task_context": task_context,
        "preferences": [],
        "has_preference": False,
        "source": "negative",
        "template_family": family,
        "split": split,
        "kind": "negative",
        "request_id": request["request_id"] if request else None,
        "request_text": request["text"] if request else None,
    }


# ---------------------------------------------------------------------------
def main():
    prefs, scopes, cues, requests, negatives = load_templates()
    items = []
    by_split = defaultdict(list)
    for r in prefs:
        by_split[r["split"]].append(r)

    # 1. Single-preference messages
    for row in prefs:
        rng = rng_for("single", row["family_id"])
        n = ITEMS_PER_OTHER_FAMILY if row["concept"] == OTHER else ITEMS_PER_FAMILY
        for _ in range(n):
            items.append(make_item(rng, [row], scopes, cues, requests))

    # 2. Two preferences sharing one scope (both phrases from the same split)
    done_pairs = set()
    for row in prefs:
        rng = rng_for("pair", row["family_id"])
        partners = [p for p in by_split[row["split"]] if p["concept"] != row["concept"]]
        for partner in rng.sample(partners, min(PAIRS_PER_FAMILY, len(partners))):
            pair = tuple(sorted([row["family_id"], partner["family_id"]]))
            if pair in done_pairs:
                continue
            done_pairs.add(pair)
            prng = rng_for("pairitems", *pair)
            for _ in range(ITEMS_PER_PAIR):
                items.append(make_item(prng, [row, partner], scopes, cues, requests))

    # 3. Contrast, override and mixed messages: preferences with different scopes or durations
    for row in prefs:
        if row["concept"] == OTHER:
            continue
        same_split = by_split[row["split"]]
        opposite = [p for p in same_split if p["concept"] == row["concept"] and p["value"] != row["value"]]
        different = [p for p in same_split if p["concept"] != row["concept"]]
        rng = rng_for("contrast", row["family_id"])
        if row["concept"] != "edit_mode":
            for _ in range(CONTRAST_PER_FAMILY):
                items.append(make_contrast(rng, row, rng.choice(opposite), scopes, cues, requests))
        rng = rng_for("override", row["family_id"])
        for _ in range(OVERRIDE_PER_FAMILY):
            items.append(make_override(rng, row, rng.choice(opposite), scopes, cues, requests))
        rng = rng_for("mixed", row["family_id"])
        for _ in range(MIXED_PER_FAMILY):
            it = make_mixed(rng, row, rng.choice(different), scopes, cues, requests)
            if it:
                items.append(it)

    # 4. Negatives: hand-written hard negatives, plus plain requests.
    #    Each base text gets a few variants with a greeting, a thank-you, or both.
    def variants(rng, base, n):
        combos = [(o, c) for o in [None] + cues["opener"] for c in [None] + cues["closer"]]
        chosen = [(None, None)] + rng.sample(combos[1:], n - 1)
        out = []
        for o, c in chosen:
            text = lower_first(base) if o and o.endswith(",") else base
            out.append(" ".join(p for p in (o, text, c) if p))
        return out

    for row in negatives:
        rng = rng_for("neg", row["family_id"])
        for text in variants(rng, row["text"], 8):
            items.append(make_negative(text, row["task_context"], row["family_id"], row["split"]))
    for task, reqs in requests.items():
        for req in reqs:
            rng = rng_for("reqneg", req["request_id"])
            split = rng.choices(["train", "val", "test"], weights=[0.7, 0.15, 0.15])[0]
            for text in variants(rng, req["text"], 4):   # fewer per request: there are many requests
                items.append(make_negative(text, task, f"req:{req['request_id']}", split, req))

    # 5. Drop exact duplicates (same text and same task context)
    from common import label_signature
    unique, seen = [], {}
    for it in items:
        key = (norm(it["text"]), it["task_context"])
        if key in seen:
            if label_signature(seen[key]) != label_signature(it):
                sys.exit(f"Conflicting labels for the same message: {it['text']!r}")
            continue
        seen[key] = it
        unique.append(it)

    # 6. Check every record against the schema and the reasoning rules
    bad = [(it["text"], e) for it in unique for e in check_record(it)]
    if bad:
        for text, e in bad[:20]:
            print(f"INVALID: {e} :: {text}")
        sys.exit(f"{len(bad)} invalid records; this is a bug in the generator or templates.")

    write_jsonl(RAW / "template_items.jsonl", unique)

    # 7. Summary
    print(f"Wrote {len(unique)} messages to data/raw/template_items.jsonl "
          f"({len(items) - len(unique)} duplicates dropped)\n")
    print("By split:   ", dict(Counter(i["split"] for i in unique)))
    print("By kind:    ", dict(Counter(i["kind"] for i in unique)))
    ps = [p for i in unique for p in i["preferences"]]
    print(f"Preferences: {len(ps)} in {sum(i['has_preference'] for i in unique)} messages")
    print("Duration:   ", dict(Counter(p["duration"] for p in ps)))
    print("Scope:      ", dict(Counter(p["scope"] for p in ps)))
    print("Scope basis:", dict(Counter(p["scope_basis"] for p in ps)))
    print("Duration basis:", dict(Counter(p["duration_basis"] for p in ps)))
    cv = Counter((p["concept"], p["value"] if p["concept"] != OTHER else "*") for p in ps)
    print("Concept values:", ", ".join(f"{c}={v}:{n}" for (c, v), n in sorted(cv.items())))


if __name__ == "__main__":
    main()
