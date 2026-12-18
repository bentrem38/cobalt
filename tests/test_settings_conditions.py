"""
Checks the memory conditions used in the evaluation.
Run from the repository root:   python -m pytest tests/test_settings_conditions.py -q
"""
from cobalt.schema import UNSPEC
from cobalt.settings.conditions import cobalt, everywhere, gold_reads, no_memory
from cobalt.settings.evaluate import load_timelines, score


def pref(concept, value, scope, duration):
    return {"concept": concept, "value": value, "scope": scope, "duration": duration}


# A small hand-made timeline: a lasting email preference, then a tutoring request,
# then a one-off in tutoring, then another tutoring request.
TIMELINE = {"turns": [
    {"turn": 1, "task": "email", "user_message": "a"},
    {"turn": 2, "task": "tutoring", "user_message": "b"},
    {"turn": 3, "task": "tutoring", "user_message": "c"},
    {"turn": 4, "task": "tutoring", "user_message": "d"},
]}
READS = [[pref("length", "short", "email", "lasting")], [],
         [pref("format", "bullets", "tutoring", "one_off")], []]


def test_cobalt_keeps_scope_and_duration():
    got = cobalt(TIMELINE, READS)
    assert got[0]["length"] == "short"            # set for email, in email
    assert got[1]["length"] == UNSPEC             # not carried into tutoring
    assert got[2]["format"] == "bullets"          # the one-off applies on its turn
    assert got[3]["format"] == UNSPEC             # and expires after it


def test_everywhere_ignores_scope_and_duration():
    got = everywhere(TIMELINE, READS)
    assert got[1]["length"] == "short"            # leaks into tutoring
    assert got[3]["format"] == "bullets"          # the one-off never expires


def test_no_memory_forgets_between_turns():
    got = no_memory(TIMELINE, READS)
    assert got[0]["length"] == "short"            # what the message itself says
    assert got[1]["length"] == UNSPEC
    assert got[2]["format"] == "bullets"
    assert got[3]["format"] == UNSPEC


def test_cobalt_with_gold_reads_is_perfect_and_everywhere_leaks():
    timelines = load_timelines()
    gold = [cobalt(tl, gold_reads(tl)) for tl in timelines]
    s = score(timelines, gold)
    assert s["applied"] == 1.0 and s["leaked"] == 0.0 and s["turn_exact"] == 1.0
    leaky = score(timelines, [everywhere(tl, gold_reads(tl)) for tl in timelines])
    assert leaky["leaked"] > 0.3
