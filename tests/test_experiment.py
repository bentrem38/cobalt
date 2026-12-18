"""
Runs the whole experiment on a few timelines with a fake assistant that follows its
instructions exactly (tests/fake_ollama.py). With such an assistant, COBALT with the
correct preferences must follow every setting, and the "everywhere" memory must leak.
Run from the repository root:   python -m pytest tests/test_experiment.py -q
"""
import json
import sys

import fake_ollama
import pytest

from cobalt.experiment import run, score


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("experiment")
    server, url = fake_ollama.start()
    argv = sys.argv
    try:
        sys.argv = ["run", "--timelines", "6", "--runs", "--base-url", url, "--out", str(out)]
        run.main()
        sys.argv = ["run", "--timelines", "6", "--runs", "--base-url", url, "--out", str(out)]
        run.main()                      # a rerun must reuse everything
        n_calls = len(fake_ollama.LOG)
        sys.argv = ["score", "--out", str(out)]
        score.main()
    finally:
        sys.argv = argv
        server.shutdown()
    return json.loads((out / "scores.json").read_text())["results"], out, n_calls


def test_cobalt_gold_follows_everything(results):
    r, _, _ = results
    assert r["cobalt_gold"]["FVS"] == 1.0
    assert r["cobalt_gold"]["FAR"] == 1.0
    assert r["cobalt_gold"]["checks"]["undecided"] == 0


def test_everywhere_leaks_more_than_cobalt(results):
    r, _, _ = results
    assert r["everywhere"]["FLR"] > r["cobalt_gold"]["FLR"]
    assert r["everywhere"]["FLR_over_no_memory"] > 0
    assert r["cobalt_gold"]["FLR_over_no_memory"] <= 0


def test_identical_prompts_generated_once(results):
    _, out, n_calls = results
    turns = [json.loads(l) for l in open(out / "turns.jsonl")]
    distinct = {t["key"] for t in turns}
    assert len(turns) > len(distinct)                     # conditions share prompts
    assert sum(1 for _ in open(out / "responses.jsonl")) == len(distinct)
