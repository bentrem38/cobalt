"""
Checks the reader's scoring code on small hand-made cases.
Run from the repository root:   python -m pytest tests/test_reader_metrics.py -q
"""
from cobalt.reader.metrics import (evidence_scores, exact_match, negative_fp_rate,
                                   preference_scores)


def pref(concept, value, scope, duration):
    return {"concept": concept, "value": value, "scope": scope, "duration": duration}


def test_levels_get_stricter():
    gold = [[pref("length", "short", "email", "lasting")]]
    pred = [[pref("length", "short", "tutoring", "lasting")]]   # wrong scope
    s = preference_scores(gold, pred)
    assert s["concept"]["f1"] == 1.0
    assert s["value"]["f1"] == 1.0
    assert s["scope"]["f1"] == 0.0
    assert s["full"]["f1"] == 0.0


def test_other_values_are_compared_as_present():
    gold = [[pref("other", "British spelling", "editing", "one_off")]]
    pred = [[pref("other", "present", "editing", "one_off")]]
    assert preference_scores(gold, pred)["full"]["f1"] == 1.0


def test_exact_match_and_negatives():
    gold = [[], [pref("emoji", "avoid", "all", "lasting")], []]
    pred = [[], [pref("emoji", "avoid", "all", "lasting")], [pref("length", "short", "email", "one_off")]]
    assert exact_match(gold, pred) == round(2 / 3, 4)
    assert negative_fp_rate(gold, pred) == 0.5


def test_evidence_ignores_spaces_and_edge_punctuation():
    text = "From now on, keep it short."
    gold = [[(0, 11, "duration"), (13, 26, "value")]]
    pred = [[(0, 12, "duration"), (12, 27, "value")]]   # grabbed the comma, space and period
    assert evidence_scores([text], gold, pred)["overall"] == 1.0
