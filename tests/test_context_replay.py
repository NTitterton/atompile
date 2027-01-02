"""The portable replay must work away from the source checkout."""

from __future__ import annotations

import json

import numpy as np
import pytest

from atompile import context_replay as replay

m = replay.m
r = m.r


def test_registered_draws_and_ties(monkeypatch):
    spec = m.o.settings()["test"]
    gaps = {k: np.zeros(480, dtype=np.int64) for k in m.tally.OTHERS}
    gaps["masked_supervised"] = np.arange(-200, 280, dtype=np.int64)
    gaps["local"] = -gaps["masked_supervised"]
    prompts = json.loads(r.QUESTIONS.read_text())["drawings"]
    known = m.tally.sensitivity(prompts, gaps)

    def forbidden():
        raise AssertionError("Replay should use the supplied protocol")

    monkeypatch.setattr(m.o, "settings", forbidden)
    assert replay.sensitivity(spec, gaps) == known
    with pytest.raises(ValueError):
        replay.sensitivity(dict(spec, draws=10), gaps)


def test_gate_and_prompt_positions():
    from atompile.fetch import digest

    paths = {
        "condition": m.o.fine.RESULT,
        "old_plan": m.o.fine.CHOICES,
        "original_scores": m.p.RESULTS,
        "plan": m.d.PLAN,
        "tokens": m.o.TOKENS,
        "questions": r.QUESTIONS,
    }
    docs = {k: json.loads(path.read_bytes()) for k, path in paths.items()}
    pins = {k: digest(path) for k, path in paths.items()}
    assert replay.condition(docs, pins) == m.o.gate(pins["condition"])
    forms = dict(train=docs["plan"]["drafts"]["train"], test=docs["questions"]["drawings"])
    replay.description(docs, pins, forms)
    docs["tokens"]["changes"]["test-0"][0] += 1
    with pytest.raises(ValueError):
        replay.description(docs, pins, forms)
    docs["condition"]["gaps"]["joint"][0] += 1
    with pytest.raises(ValueError):
        replay.condition(docs, pins)


def test_missing_practice_drawings(monkeypatch):
    monkeypatch.setattr(m, "games", lambda db: iter([]))
    with pytest.raises(ValueError):
        replay.learning({}, {}, ["X00Y012301230123"])
    with pytest.raises(ValueError):
        replay.require({}, {})
