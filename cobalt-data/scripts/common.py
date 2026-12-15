"""
common.py - the single source of truth for the COBALT dataset.

Every other script imports this file, so the label schema, the labeling rules,
the folder layout and the record checks live in exactly one place.
It is not run on its own. README.md explains the same rules with examples.

THE RECORD (one message)
------------------------
A message carries a LIST of preferences, not a fixed set of columns. Each
preference records its answer AND the reasoning behind it: the exact words in
the message that set its value, its scope and its duration, plus the rule
("basis") that turned those words into a label.

{"id": "t_...", "text": "From now on, for my emails, keep it formal, but when you're
                         tutoring me, make it sound relaxed and friendly.",
 "task_context": "tutoring",
 "preferences": [
   {"concept": "formality", "value": "formal", "value_words": "keep it formal",
    "scope": "email",  "scope_words": "for my emails",  "scope_basis": "named_task",
    "duration": "lasting", "duration_words": "From now on", "duration_basis": "lasting_cue",
    "update_words": ""},
   {"concept": "formality", "value": "casual", "value_words": "make it sound relaxed and friendly",
    "scope": "tutoring", "scope_words": "when you're tutoring me", "scope_basis": "named_task",
    "duration": "lasting", "duration_words": "From now on", "duration_basis": "lasting_cue",
    "update_words": ""}],
 "has_preference": true, "source": "template", "template_family": "frm_f_01+frm_c_03",
 "split": "train"}

THE RULES (what each basis means)
---------------------------------
scope_basis
  named_task     words name a task category ("for my emails")       -> that task
  named_all      words cover every task ("for everything")          -> all
  this_instance  words point at this one item ("for this email")    -> current task, one-off
  current_task   no scope words at all                              -> current task
duration_basis
  lasting_cue    a "from now on" cue                                -> lasting
  one_off_cue    a "just this once" cue                             -> one_off
  this_instance  no cue, but the scope words point at this item     -> one_off
  named_scope    no cue, but a task category or "all" is named      -> lasting
  current_message no cue and no scope words                         -> one_off
A cue at the start of a message covers every preference in it, unless a later
clause has its own cue ("..., but just this once, ...").
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Folder layout (everything is relative to the cobalt-data/ folder)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates"
RAW = ROOT / "data" / "raw"          # made by scripts, never edited by hand
INTERIM = ROOT / "data" / "interim"  # paraphrase batches, replies, human rows
FINAL = ROOT / "data" / "final"      # the frozen dataset the modelers use
ANNOT = ROOT / "annotation"          # manually completed CSVs

SEED = 646  # fixed seed: every run produces the same output

# ---------------------------------------------------------------------------
# Label schema
# ---------------------------------------------------------------------------
TASKS = ["tutoring", "email", "editing"]

# The concept bottleneck: five named concepts the reader is trained on and the
# checkers can score, plus "other" for any preference outside them. An "other"
# preference keeps the user's words as its value, so the reader can show what it
# noticed but cannot name.
CONCEPTS = {
    "length":    ["short", "detailed"],
    "format":    ["bullets", "prose"],
    "formality": ["formal", "casual"],
    "emoji":     ["use", "avoid"],
    "edit_mode": ["feedback_only", "rewrite"],
}
OTHER = "other"
ALL_CONCEPTS = list(CONCEPTS) + [OTHER]
UNSPEC = "unspecified"   # used only in derived views (e.g. timeline gold settings)

# edit_mode only makes sense when the user hands over their own text to improve.
# That task is "editing", even when the text is an email draft.
CONCEPT_TASKS = {c: set(TASKS) for c in ALL_CONCEPTS}
CONCEPT_TASKS["edit_mode"] = {"editing"}

SCOPES = TASKS + ["all"]
DURATIONS = ["one_off", "lasting"]
SCOPE_BASES = ["named_task", "named_all", "this_instance", "current_task"]
DURATION_BASES = ["lasting_cue", "one_off_cue", "this_instance", "named_scope", "current_message"]
SOURCES = ["template", "negative", "paraphrase", "human"]
SPLITS = ["train", "val", "test", "test_human"]

FIELDS = ["id", "text", "task_context", "preferences", "has_preference",
          "source", "template_family", "split"]
PREF_FIELDS = ["concept", "value", "value_words", "scope", "scope_words", "scope_basis",
               "duration", "duration_words", "duration_basis", "update_words"]
WORD_FIELDS = ["value_words", "scope_words", "duration_words", "update_words"]

# Plain-English meaning of each label, used in paraphrase prompts and previews.
MEANING = {
    ("length", "short"): "responses should be short",
    ("length", "detailed"): "responses should be long and detailed",
    ("format", "bullets"): "use bullet points",
    ("format", "prose"): "use paragraphs, not bullet points",
    ("formality", "formal"): "use a formal, professional tone",
    ("formality", "casual"): "use a casual, relaxed tone",
    ("emoji", "use"): "include emojis",
    ("emoji", "avoid"): "do not use emojis",
    ("edit_mode", "feedback_only"): "give feedback only; do not rewrite the user's text",
    ("edit_mode", "rewrite"): "rewrite the user's text fully",
}


def meaning(p):
    if p["concept"] == OTHER:
        return f"other preference: {p['value']}"
    return MEANING[(p["concept"], p["value"])]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def make_id(prefix, *parts):
    """Stable short id from content, so reruns give the same ids."""
    h = hashlib.sha1("||".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return f"{prefix}_{h[:12]}"


def norm(text):
    """Lowercase, strip punctuation and extra spaces: used for duplicate checks."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text):
    return set(norm(text).split())


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _canon(s):
    """Same length as s: lowercase, straight apostrophes and quotes."""
    return s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').lower()


def clean_words(words):
    """Evidence words as typed: trims spaces and outer punctuation."""
    return (words or "").strip().strip(" .,;:!?\"“”").strip()


def find_words(text, words):
    """(start, end) of the evidence words inside text, ignoring case; None if absent."""
    w = clean_words(words)
    if not w:
        return None
    i = _canon(text).find(_canon(w))
    return (i, i + len(w)) if i >= 0 else None


def exact_words(text, words):
    """The evidence words exactly as they appear in text (original case), or '' if absent."""
    span = find_words(text, words)
    return text[span[0]:span[1]] if span else ""


def pref_key(p):
    """What a preference says, without its evidence: used to compare labels."""
    value = "*" if p["concept"] == OTHER else p["value"]
    return (p["concept"], value, p["scope"], p["duration"])


def label_signature(r):
    """A compact string of a record's labels, used to group and compare records."""
    return "|".join("/".join(k) for k in sorted(pref_key(p) for p in r["preferences"])) or "none"


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    sys.exit(f"Bad JSON on line {n} of {path}: {e}")
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_csv(path):
    """Reads CSVs saved from spreadsheet programs (handles the BOM that Excel adds)."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"Missing file: {path}")
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for n, row in enumerate(csv.DictReader(f), 2):
            if None in row:  # more cells than header columns
                sys.exit(f"{path.name} row {n} has more cells than the header. "
                         "A cell probably contains a comma without quotes around it.")
            rows.append({(k or "").strip(): (v or "").strip() for k, v in row.items()})
    return rows


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sentence_case(s):
    s = s.strip()
    return s[:1].upper() + s[1:] if s else s


def end_punct(s):
    s = s.strip()
    return s if s[-1:] in ".!?" else s + "."


# ---------------------------------------------------------------------------
# The reasoning rules, as code
# ---------------------------------------------------------------------------
def infer_bases(p, task_context):
    """Works out scope_basis and duration_basis from the labels and the evidence
    words, using the rules at the top of this file. Returns (scope_basis,
    duration_basis, problems). Used for human-written rows, annotation sheets and
    paraphrases, so every source follows the same rules."""
    probs = []
    sw, dw = clean_words(p.get("scope_words")), clean_words(p.get("duration_words"))
    scope, dur = p.get("scope"), p.get("duration")
    if scope == "all":
        sb = "named_all"
        if not sw:
            probs.append("scope 'all' needs the words that say so (e.g. 'for everything')")
    elif not sw:
        sb = "current_task"
        if scope != task_context:
            probs.append(f"scope '{scope}' is not the current task ({task_context}), so fill in the words that name it")
    elif dur == "one_off":
        sb = "this_instance"
    else:
        sb = "named_task"
    if dw:
        db = "lasting_cue" if dur == "lasting" else "one_off_cue"
    elif dur == "one_off":
        db = "this_instance" if sw else "current_message"
    else:
        db = "named_scope"
        if not sw:
            probs.append("a lasting preference with no scope words needs the words that make it lasting (e.g. 'from now on')")
    return sb, db, probs


def check_pref(p, text, task_context):
    """Problems with one preference inside a message (empty list = valid)."""
    errs = [f"missing '{k}'" for k in PREF_FIELDS if k not in p]
    if errs:
        return errs
    c, v = p["concept"], p["value"]
    if c not in ALL_CONCEPTS:
        return [f"unknown concept '{c}' (use one of {ALL_CONCEPTS})"]
    if c == OTHER:
        if not isinstance(v, str) or not v.strip():
            errs.append("an 'other' preference needs a short description as its value")
    elif v not in CONCEPTS[c]:
        errs.append(f"{c}='{v}' is not one of {CONCEPTS[c]}")
    if p["scope"] not in SCOPES:
        errs.append(f"scope '{p['scope']}' is not one of {SCOPES}")
    if p["duration"] not in DURATIONS:
        errs.append(f"duration '{p['duration']}' is not one of {DURATIONS}")
    if errs:
        return errs
    if not clean_words(p["value_words"]):
        errs.append(f"{c}: value_words is empty (copy the words that express the preference)")
    for f in WORD_FIELDS:
        if clean_words(p[f]) and find_words(text, p[f]) is None:
            errs.append(f"{c}: {f} '{p[f]}' does not appear in the message")
    if p["duration"] == "one_off" and p["scope"] != task_context:
        errs.append(f"{c}: a one-off preference must apply to the current task ({task_context})")
    if p["scope"] not in CONCEPT_TASKS[c] and p["scope"] != "all":
        errs.append(f"{c}: cannot be scoped to {p['scope']} (only {sorted(CONCEPT_TASKS[c])} or all)")
    if clean_words(p["update_words"]) and p["duration"] != "lasting":
        errs.append(f"{c}: an update (change of mind) only applies to lasting preferences")
    sb, db, probs = infer_bases(p, task_context)
    errs += [f"{c}: {x}" for x in probs]
    if p["scope_basis"] != sb:
        errs.append(f"{c}: scope_basis '{p['scope_basis']}' should be '{sb}' given the words")
    if p["duration_basis"] != db:
        errs.append(f"{c}: duration_basis '{p['duration_basis']}' should be '{db}' given the words")
    return errs


def check_record(r):
    """Returns a list of problems with one record (empty list = valid)."""
    errs = [f"missing field '{k}'" for k in FIELDS if k not in r]
    if errs:
        return errs
    if not isinstance(r["text"], str) or not r["text"].strip():
        errs.append("empty text")
    if r["task_context"] not in TASKS:
        errs.append(f"task_context '{r['task_context']}' not in {TASKS}")
        return errs
    prefs = r["preferences"]
    if not isinstance(prefs, list):
        return errs + ["preferences is not a list"]
    if bool(prefs) != r["has_preference"]:
        errs.append("has_preference disagrees with the preference list")
    for p in prefs:
        errs += check_pref(p, r["text"], r["task_context"])
    # the same concept cannot get two values for the same scope and duration
    seen = {}
    for p in prefs:
        if p.get("concept") == OTHER:
            continue
        k = (p.get("concept"), p.get("scope"), p.get("duration"))
        if k in seen and seen[k] != p.get("value"):
            errs.append(f"contradiction: {k[0]} is both {seen[k]} and {p.get('value')} for {k[1]}, {k[2]}")
        seen[k] = p.get("value")
    if r["source"] not in SOURCES:
        errs.append(f"source '{r['source']}' not in {SOURCES}")
    if r["split"] not in SPLITS:
        errs.append(f"split '{r['split']}' not in {SPLITS}")
    return errs


def add_spans(r):
    """Adds character offsets of every evidence field (for token-tagging models)."""
    for p in r["preferences"]:
        p["spans"] = {f.replace("_words", ""): list(find_words(r["text"], p[f]))
                      for f in WORD_FIELDS if clean_words(p[f]) and find_words(r["text"], p[f])}
    return r


def explain(p):
    """One readable line of a preference's reasoning, for previews and spot checks."""
    val = f"{p['concept']}={p['value']}"
    scope_why = {"named_task": f"'{p['scope_words']}'", "named_all": f"'{p['scope_words']}'",
                 "this_instance": f"'{p['scope_words']}'",
                 "current_task": "no scope words, so the current task"}[p["scope_basis"]]
    dur_why = {"lasting_cue": f"'{p['duration_words']}'", "one_off_cue": f"'{p['duration_words']}'",
               "this_instance": "the scope points at this one item",
               "named_scope": "no cue, but a task category is named",
               "current_message": "no cue and no scope words, so this message only"}[p["duration_basis"]]
    upd = f"; changes an earlier setting ('{p['update_words']}')" if clean_words(p["update_words"]) else ""
    return f"{val} <- '{p['value_words']}' | scope {p['scope']} <- {scope_why} | {p['duration']} <- {dur_why}{upd}"


def describe(r):
    """Numbered plain-English meaning of a record's preferences (paraphrase prompts)."""
    if not r["has_preference"]:
        return "no formatting preference, just a request"
    parts = []
    for i, p in enumerate(r["preferences"], 1):
        if p["duration"] == "one_off":
            where, when = "only the current message", "just this once"
        else:
            where = "all tasks" if p["scope"] == "all" else f"{p['scope']} tasks"
            when = "from now on"
        need = []
        if clean_words(p["scope_words"]):
            need.append("words that say which task(s)")
        if clean_words(p["duration_words"]):
            need.append("words that say how long")
        parts.append(f"({i}) {meaning(p)} | applies to: {where} | how long: {when}"
                     + (f" | keep {' and '.join(need)}" if need else " | no task or time words"))
    return " ; ".join(parts)


# ---------------------------------------------------------------------------
# Reading manually entered labels (human-written set and annotation sheets)
# ---------------------------------------------------------------------------
# A sheet has one row per PREFERENCE. A row with an empty text cell continues the
# message above it, so a message with two preferences takes two rows.
SHEET_PREF_COLS = ["concept", "value", "value_words", "scope", "scope_words",
                   "duration", "duration_words", "update_words"]

CONCEPT_ALIASES = {"tone": "formality", "emojis": "emoji", "edit mode": "edit_mode",
                   "editmode": "edit_mode", "edit": "edit_mode", "others": "other", "style": "other"}
ALIASES = {
    "short": "short", "brief": "short", "concise": "short",
    "detailed": "detailed", "long": "detailed", "detail": "detailed",
    "bullets": "bullets", "bullet": "bullets", "list": "bullets",
    "prose": "prose", "paragraphs": "prose", "paragraph": "prose",
    "formal": "formal", "casual": "casual", "informal": "casual",
    "use": "use", "yes": "use", "avoid": "avoid", "no": "avoid", "none": "avoid",
    "feedback_only": "feedback_only", "feedback": "feedback_only", "feedback only": "feedback_only",
    "rewrite": "rewrite",
    "one_off": "one_off", "one-off": "one_off", "one off": "one_off", "once": "one_off",
    "lasting": "lasting", "from now on": "lasting", "permanent": "lasting",
    "all": "all", "everything": "all",
    "tutoring": "tutoring", "email": "email", "emails": "email", "editing": "editing", "edit": "editing",
}


def group_sheet_rows(rows):
    """Groups sheet rows into messages: [(row_number, head_row, [rows...])]."""
    groups = []
    for n, row in enumerate(rows, 2):
        has_text = bool(row.get("text"))
        has_any = any(row.get(c) for c in SHEET_PREF_COLS)
        if has_text:
            groups.append((n, row, [row]))
        elif has_any:
            if not groups:
                groups.append((n, row, [row]))  # orphan: reported by the parser
            else:
                groups[-1][2].append(row)
    return groups


def parse_sheet_prefs(rows, text, task_context):
    """Turns the rows of one message into (preferences, problems)."""
    prefs, problems = [], []
    for row in rows:
        raw_c = row.get("concept", "").strip().lower()
        if not raw_c and not any(row.get(c) for c in SHEET_PREF_COLS[1:]):
            continue  # a message without a preference
        c = CONCEPT_ALIASES.get(raw_c, raw_c)
        if c not in ALL_CONCEPTS:
            problems.append(f"concept '{row.get('concept')}' is not one of {ALL_CONCEPTS}")
            continue
        raw_v = row.get("value", "").strip()
        v = raw_v if c == OTHER else ALIASES.get(raw_v.lower(), raw_v.lower())
        scope = ALIASES.get(row.get("scope", "").strip().lower(), row.get("scope", "").strip().lower())
        dur = ALIASES.get(row.get("duration", "").strip().lower(), row.get("duration", "").strip().lower())
        p = {"concept": c, "value": v, "scope": scope, "duration": dur}
        for f in WORD_FIELDS:   # store the words exactly as they appear in the message
            typed = clean_words(row.get(f, ""))
            p[f] = exact_words(text, typed) if typed and find_words(text, typed) else typed
        sb, db, _ = infer_bases(p, task_context)
        p["scope_basis"], p["duration_basis"] = sb, db
        prefs.append({k: p[k] for k in PREF_FIELDS})
    return prefs, problems
