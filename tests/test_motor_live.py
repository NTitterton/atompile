"""Paired single-edit policies and action commitment checks without GPUs."""

import copy

import numpy as np
import pytest

from nanollm.rival import game, league, program
from nanollm.workshop import head
from nanollm.workshop import motor_live as live


def test_draws_preserve_each_start_and_every_policy():
    z = live.resample()
    assert z.shape == (8192, 96)
    assert z.min() == 0 and z.max() == 95
    assert ((z % 6) == np.arange(96) % 6).all()
    start = live.readings()
    assert start["mode"] == dict(dt=0.02, pitches=16)
    assert len(start["cases"]) == 96
    for i, c in enumerate(start["cases"]):
        assert c["builds"] == [game.openings()[i % 6].program]


def reply(prompts, labels):
    moves = [program.Edit(1, 0, 59, int(k == "motor"), 0, 0) for k in labels]
    scores = np.zeros((len(moves), head.N_FIELDS, head.WORDS))
    for i, m in enumerate(moves):
        scores[i, range(6), list(m.values)] = 1.0
    return dict(
        probabilities=scores.tolist(),
        codes=[str(m) for m in moves],
        tokens=[847] * len(moves),
        conditioning=live.fingerprint(dict(prompts=prompts, policies=labels)),
    )


def stub(monkeypatch):
    monkeypatch.setattr(live, "origins", lambda: {"adapter": "test"})
    monkeypatch.setattr(
        live, "prompts", lambda root: ({}, [f"fixed {i}" for i in range(96)], [1] * 96)
    )


def test_every_request_equal_no_early_selection(tmp_path, monkeypatch):
    stub(monkeypatch)
    with pytest.raises(ValueError):
        live.locked(tmp_path, None)
    book = live.proposals(tmp_path, respond=reply, reserve=1)
    assert len(book["requests"]) == 96 and len(book["receipts"]) == 12
    rows = []
    assert live.proposals(tmp_path, emit=lambda *a: rows.append(a)) == book
    assert [r[0]["index"] for r in rows] == list(range(96))
    assert all(list(r[2]) == ["sft", "speed", "motor"] for r in rows)
    info = live.behaviors(book)
    assert info["same_machine"]["speed-sft"] == 96 and info["same_machine"]["motor-sft"] == 0
    assert info["policies"]["motor"]["correct"] == 96
    spec = live.plan(book)
    assert spec["mode"] == dict(dt=0.005, pitches=16)
    assert len(spec["cases"]) == 96
    for case in spec["cases"]:
        assert set(case["groups"]) == {"opening", "sft", "speed", "motor"}
        assert case["groups"]["speed"] == case["groups"]["sft"]
        assert case["groups"]["motor"] != case["groups"]["sft"]
    changed = copy.deepcopy(book)
    changed["requests"][0]["builds"]["motor"][3] = 2.0
    with pytest.raises(ValueError, match="Invalid"):
        live.plan(changed)
    path = live.batch_path(tmp_path, 8)
    path.rename(tmp_path / "best")
    data = league.restore(tmp_path / "best")
    data["output"]["codes"][0] = str(program.Edit(3, 0, 59, 0, 0, 0))
    league.store(path, data)
    with pytest.raises(ValueError, match="greedy"):
        live.proposals(tmp_path)
