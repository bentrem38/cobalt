"""
Runs the hand-edit test with the fake assistant (tests/fake_ollama.py), which follows its
instructions exactly: every edit must succeed and change nothing else. The repair part is
run on a step 6 output built with the same fake assistant.
Run from the repository root:   python -m pytest tests/test_intervene.py -q
"""
import json
import sys

import fake_ollama
import pytest

from cobalt.experiment import intervene, run


@pytest.fixture(scope="module")
def scores(tmp_path_factory):
    exp = tmp_path_factory.mktemp("experiment")
    out = tmp_path_factory.mktemp("intervention")
    server, url = fake_ollama.start()
    argv = sys.argv
    try:
        sys.argv = ["run", "--timelines", "3", "--runs", "--base-url", url, "--out", str(exp)]
        run.main()
        sys.argv = ["intervene", "--per-task", "4", "--base-url", url, "--out", str(out),
                    "--experiment-out", str(exp)]
        intervene.main()
    finally:
        sys.argv = argv
        server.shutdown()
    return json.loads((out / "scores.json").read_text())


def test_every_edit_takes_effect_and_changes_nothing_else(scores):
    flip = scores["flip"]["all"]
    assert flip["edits"] > 0
    assert flip["success"] == 1.0
    assert flip["preserved"] == 1.0
    assert flip["effect"] > 0


def test_each_concept_was_edited(scores):
    for concept in ("length", "format", "formality", "emoji", "edit_mode"):
        assert concept in scores["flip"], concept


def test_repair_needs_a_reader_run(scores):
    assert scores["repair"] == {}     # step 6 here ran without a reader, so nothing to repair
