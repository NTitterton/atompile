"""Verify the training selection and the exact paired resampling from portable rows."""

import json

import numpy as np
import pytest

from atompile import reward_replay as replay
from atompile.fetch import digest

r, m = replay.r, replay.m


def test_registered_draws_and_ties(monkeypatch):
    spec = r.settings()["test"]
    gaps = {k: np.zeros(480, dtype=np.int64) for k in m.tally.OTHERS}
    gaps["supervised"] = np.arange(-200, 280, dtype=np.int64)
    gaps["local"] = -gaps["supervised"]
    prompts = json.loads(r.QUESTIONS.read_text())["drawings"]
    known = m.tally.sensitivity(prompts, gaps)

    def forbidden():
        raise AssertionError("Replay should use the supplied protocol")

    monkeypatch.setattr(r, "settings", forbidden)
    assert replay.sensitivity(spec, gaps) == known
    with pytest.raises(ValueError):
        replay.sensitivity(dict(spec, draws=10), gaps)


def test_regenerate_selection_and_no_seen_rotation():
    sources = {
        "protocol": r.CFG,
        "plan": m.d.PLAN,
        "tasks": m.p.TASKS,
        "practice": r.PRACTICE,
        "questions": r.QUESTIONS,
        "inputs": m.ballot.TOKEN,
        "earlier": r.e.ANSWERS,
        "neighborhoods": r.e.PLAN,
    }
    docs = {k: json.loads(path.read_text()) for k, path in sources.items()}
    pins = {k: digest(v) for k, v in sources.items()}
    forms = replay.check_panels(docs, pins)
    assert forms["train"] == docs["practice"]["drawings"]
    assert forms["test"] == docs["questions"]["drawings"]
    docs["questions"]["drawings"][0] = forms["train"][0]
    with pytest.raises(ValueError):
        replay.check_panels(docs, pins)


def test_grid_alignment(monkeypatch):
    word = "0123" * 4
    sample = m.scores.Result((0,) * 5, np.zeros((0, 3), np.int64), "a" * 64)
    data = [(word, k, sample) for k in r.STEPS]
    monkeypatch.setattr(m, "trials", lambda *_: iter(data))
    assert replay.trials(None, "test", [word]) == {word: {k: sample.pack() for k in r.STEPS}}
    data.reverse()
    with pytest.raises(ValueError):
        replay.trials(None, "test", [word])
    data.reverse()
    data.append(data[-1])
    with pytest.raises(ValueError):
        replay.trials(None, "test", [word])
