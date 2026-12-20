"""
Checks that the reader's slot format can represent every label in the dataset, and
that the settings store replay reproduces the timelines' gold answers.

Run from the repository root:   python -m pytest tests/test_reader_data.py -q
Needs the built dataset (cd cobalt-data && python scripts/rebuild.py).
"""
import json

import pytest

from cobalt.reader.data import (SLOTS, allowed_mask, canonical, decode_slots, encode_slots,
                                evidence_spans, load_records, tags_to_spans, token_tags)
from cobalt.schema import FINAL
from cobalt.settings.replay import replay

SPLITS = ["train", "val", "test"]


@pytest.mark.parametrize("split", SPLITS)
def test_slots_round_trip(split):
    """Encoding a record's preferences into slots and decoding them loses nothing."""
    for r in load_records(split):
        labels = encode_slots(r)
        assert canonical(decode_slots(labels, r["task_context"])) == canonical(r["preferences"]), r["id"]


@pytest.mark.parametrize("split", SPLITS)
def test_mask_never_hides_gold(split):
    """The one-off mask never removes a correct label."""
    for r in load_records(split):
        mask = allowed_mask(r["task_context"])
        for i, k in enumerate(encode_slots(r)):
            assert k == 0 or mask[i], (r["id"], SLOTS[i])


@pytest.mark.parametrize("split", SPLITS)
def test_evidence_spans_match_words(split):
    """Every evidence span points at the words recorded for it."""
    for r in load_records(split):
        for p in r["preferences"]:
            for kind, (a, b) in p["spans"].items():
                words = p[f"{kind}_words"]
                assert r["text"][a:b].lower() == words.lower(), (r["id"], kind)
        assert all(a < b for a, b, _ in evidence_spans(r))


def test_two_other_preferences_in_one_slot_count_once():
    """Human-written messages can hold two free-form ("other") requests with the same
    scope and duration; the slot only says one is present, so they encode once."""
    pref = lambda v: {"concept": "other", "value": v, "scope": "tutoring", "duration": "one_off", "spans": {}}
    r = {"id": "x", "task_context": "tutoring", "text": "t",
         "preferences": [pref("use British spelling"), pref("cite sources")]}
    labels = encode_slots(r)
    assert sum(1 for k in labels if k) == 1
    assert canonical(decode_slots(labels, "tutoring")) == canonical(r["preferences"])


def test_token_tags_round_trip():
    """Word-level offsets tagged and merged back give the original spans."""
    text = "From now on, for my emails, keep it formal."
    words, pos = [], 0
    for w in text.split(" "):
        words.append((pos, pos + len(w)))
        pos += len(w) + 1
    spans = [(0, 11, "duration"), (13, 26, "scope"), (28, 42, "value")]
    offsets = [None] + words + [None]   # special tokens at both ends
    tags = token_tags(offsets, spans)
    assert tags[0] == -100 and tags[-1] == -100
    merged = tags_to_spans(offsets, tags)
    assert [(s[2]) for s in merged] == ["duration", "scope", "value"]
    for (a, b, k), (ga, gb, gk) in zip(merged, spans):
        assert k == gk and text[a:b].rstrip(",.") == text[ga:gb].rstrip(",.")


def test_replay_with_gold_reader_matches_timelines():
    """Feeding each turn's gold preferences through the store reproduces the gold
    active and must-not-apply settings at every turn of every timeline."""
    with open(FINAL / "timelines.jsonl", encoding="utf-8") as f:
        timelines = [json.loads(line) for line in f]
    assert timelines
    for tl in timelines:
        gold = iter([t["statement_preferences"] or [] for t in tl["turns"]])
        result = replay(tl, lambda message, task: next(gold))
        for got, want in zip(result, tl["turns"]):
            assert got["active"] == want["gold_active"], (tl["timeline_id"], want["turn"])
            assert got["inactive"] == want["gold_inactive"], (tl["timeline_id"], want["turn"])
            assert got["store"] == want["gold_store"], (tl["timeline_id"], want["turn"])
