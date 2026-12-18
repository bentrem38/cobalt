"""
data.py - turns dataset records into training targets for the preference reader,
and turns the reader's predictions back into preferences.

THE BOTTLENECK (what the reader predicts)
-----------------------------------------
Each message has a list of preferences, and each preference has a concept, a value,
a scope and a duration. In the dataset, no message has two preferences with the
same (concept, scope, duration), so the list can be stored losslessly as a fixed
table of SLOTS, one per (concept, scope, duration):

    slot ("length", "email", "lasting")  ->  none | short | detailed
    slot ("emoji", "all", "one_off")     ->  none | use | avoid
    slot ("other", "tutoring", "lasting")->  none | present

The reader predicts one class per slot. Every prediction is a named, readable
setting, which is what makes the store inspectable and editable by hand.

Slots that the labeling rules make impossible are left out:
  * edit_mode applies only to the editing task (rule 8), so its only scope is editing;
  * a one-off preference always applies to the current task (rule 7), so at
    prediction time one-off slots for other scopes are masked (see allowed_mask).

The model also tags the evidence words in the message (value, scope, duration and
update words), so the "does it rely on the right words" question can be measured.
Evidence comes from the records' character spans.

Standard library only, so it runs anywhere and can be tested without a GPU.
"""
import json

from cobalt.schema import CONCEPT_TASKS, CONCEPTS, DURATIONS, FINAL, OTHER, SCOPES

NONE = "none"
PRESENT = "present"   # the single value class for "other"
EVIDENCE_TYPES = ["value", "scope", "duration", "update"]
# BIO tags for token classification: O, then B-/I- for each evidence type
TAGS = ["O"] + [f"{p}-{t}" for t in EVIDENCE_TYPES for p in ("B", "I")]
TAG_ID = {t: i for i, t in enumerate(TAGS)}


def _slot_values(concept):
    """Class list of a slot: "none" first (index 0), then the concept's values."""
    return [NONE] + (list(CONCEPTS[concept]) if concept != OTHER else [PRESENT])


def _slot_scopes(concept):
    """Scopes a concept can take; edit_mode only applies to editing (rule 8)."""
    if concept == "edit_mode":
        return [s for s in SCOPES if s in CONCEPT_TASKS[concept]]
    return list(SCOPES)


# The slot table: list of (concept, scope, duration), and each slot's classes.
SLOTS = [(c, s, d) for c in list(CONCEPTS) + [OTHER] for s in _slot_scopes(c) for d in DURATIONS]
SLOT_INDEX = {slot: i for i, slot in enumerate(SLOTS)}
SLOT_CLASSES = [_slot_values(c) for c, _, _ in SLOTS]
NUM_CLASSES = [len(v) for v in SLOT_CLASSES]


# ---------------------------------------------------------------------------
# Records -> targets
# ---------------------------------------------------------------------------
def encode_slots(record):
    """Class index for every slot (0 = none)."""
    labels = [0] * len(SLOTS)
    for p in record["preferences"]:
        slot = (p["concept"], p["scope"], p["duration"])
        if slot not in SLOT_INDEX:
            raise ValueError(f"{record['id']}: preference {slot} has no slot")
        value = p["value"] if p["concept"] != OTHER else PRESENT
        i = SLOT_INDEX[slot]
        if labels[i] != 0:
            if p["concept"] == OTHER:
                continue   # two "other" preferences in one slot both just mean "present"
            raise ValueError(f"{record['id']}: two preferences share slot {slot}")
        labels[i] = SLOT_CLASSES[i].index(value)
    return labels


def evidence_spans(record):
    """Sorted, de-duplicated (start, end, type) character spans of the evidence."""
    out = set()
    for p in record["preferences"]:
        for kind, (start, end) in p.get("spans", {}).items():
            if kind in EVIDENCE_TYPES and end > start:
                out.add((start, end, kind))
    return sorted(out)


def allowed_mask(task_context):
    """True for slots that can hold a value when the user is in this task.
    One-off preferences only ever apply to the current task (rule 7)."""
    return [d != "one_off" or s == task_context for _, s, d in SLOTS]


def to_example(record):
    """One training example: the inputs plus every target."""
    return {
        "id": record["id"],
        "task": record["task_context"],
        "text": record["text"],
        "slots": encode_slots(record),
        "evidence": evidence_spans(record),
        "source": record.get("source", ""),
        "kind": record.get("kind", ""),
    }


def load_records(split):
    """Reads data/final/<split>.jsonl (train, val, test or test_human)."""
    path = FINAL / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: cd cobalt-data && python scripts/rebuild.py")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(split):
    """A split as training examples (see to_example)."""
    return [to_example(r) for r in load_records(split)]


# ---------------------------------------------------------------------------
# Predictions -> preferences
# ---------------------------------------------------------------------------
def decode_slots(labels, task_context=None):
    """Turns per-slot class indices back into a preference list.
    With task_context, one-off predictions for other tasks are dropped."""
    mask = allowed_mask(task_context) if task_context else [True] * len(SLOTS)
    prefs = []
    for i, k in enumerate(labels):
        if k == 0 or not mask[i]:
            continue
        concept, scope, duration = SLOTS[i]
        prefs.append({"concept": concept, "value": SLOT_CLASSES[i][k],
                      "scope": scope, "duration": duration})
    return prefs


def canonical(prefs):
    """Comparable form of a preference list: a set of (concept, value, scope, duration),
    with every 'other' value collapsed to 'present'."""
    return {(p["concept"], p["value"] if p["concept"] != OTHER else PRESENT,
             p["scope"], p["duration"]) for p in prefs}


# ---------------------------------------------------------------------------
# Evidence: character spans -> token tags
# ---------------------------------------------------------------------------
def token_tags(offsets, spans):
    """BIO tag ids for tokens, given each token's (start, end) character offsets
    in the message and the evidence spans. Tokens with offsets None (special tokens,
    the task prefix) get -100 so the loss ignores them."""
    # A token gets B-<type> when it starts a span and I-<type> when it continues the
    # same span, so two adjacent spans of one type stay separate. Overlap (not
    # containment) is used because subword tokens can start before a span, e.g. a
    # leading space.
    tags = []
    prev = None   # the span the previous token belonged to
    for off in offsets:
        if off is None or off[1] <= off[0]:
            tags.append(-100)
            prev = None
            continue
        a, b = off
        hit = None
        for span in spans:
            s, e, _ = span
            if a < e and b > s:   # token overlaps the span
                hit = span
                break
        if hit is None:
            tags.append(TAG_ID["O"])
            prev = None
        else:
            prefix = "I" if prev == hit else "B"
            tags.append(TAG_ID[f"{prefix}-{hit[2]}"])
            prev = hit
    return tags


def tags_to_spans(offsets, tag_ids):
    """Inverse of token_tags: merges tagged tokens into (start, end, type) spans."""
    spans, cur = [], None
    for off, t in zip(offsets, tag_ids):
        tag = TAGS[t] if isinstance(t, int) and 0 <= t < len(TAGS) else "O"
        if off is None or tag == "O":
            if cur:
                spans.append(tuple(cur))
            cur = None
            continue
        prefix, kind = tag.split("-", 1)
        if prefix == "B" or cur is None or cur[2] != kind:
            if cur:
                spans.append(tuple(cur))
            cur = [off[0], off[1], kind]
        else:
            cur[1] = off[1]
    if cur:
        spans.append(tuple(cur))
    return spans


if __name__ == "__main__":
    from collections import Counter
    print(f"{len(SLOTS)} slots, {sum(NUM_CLASSES)} output classes in total")
    for split in ("train", "val", "test"):
        ex = load_split(split)
        filled = Counter(SLOTS[i] for e in ex for i, k in enumerate(e["slots"]) if k)
        print(f"{split}: {len(ex)} messages, {sum(filled.values())} filled slots, "
              f"{sum(1 for e in ex if not any(e['slots']))} with no preference")
