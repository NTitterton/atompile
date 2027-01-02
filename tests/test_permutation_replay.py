"""Verify permutation metadata and full-batch linkage."""

import json

import numpy as np
import pytest

from atompile import permutation_replay as replay

r, m = replay.r, replay.m


def test_group_direction():
    ticket = json.loads(r.TOKENS.read_bytes())
    plan = json.loads(r.PLAN.read_bytes())
    source = dict(inputs=ticket, questions=plan)
    groups = replay.groups(source)
    assert [g["view"] for g in groups] == [v for v in r.VIEWS for _ in range(2)]
    groups[4]["maps"] = groups[2]["maps"]
    with pytest.raises(ValueError):
        replay.groups(source)


def test_move_identity():
    uniform = {name: [0] * 480 for name in m.ballot.TEAMS}
    controls = {v: {k: uniform for k in m.p.ROLES} for v in r.VIEWS}
    rows = list(m.moves(controls))
    assert len(rows) == m.sizes()["moves"]["test"]
    for v, i, c, o in m.bindings("test"):
        offset = (r.VIEWS.index(v) * 480 + i) * 14
        a, b = rows[offset], rows[offset + 7]
        assert (a["role"], a["marker"], a["answer"]) == ("designer", c.index(0), "00")
        assert (b["role"], b["marker"], b["answer"]) == ("inspector", o.index(0), "00")
    uniform["base"][0] = True
    with pytest.raises(ValueError):
        next(m.moves(controls))


def test_no_narrowing_and_truncation(monkeypatch):
    raw = np.zeros((1440, 32), dtype=np.float32)
    row = next(m.readout(dict.fromkeys(m.ballot.PLAYERS, raw)))
    monkeypatch.setattr(m.joined, "rows", lambda *_: iter([row]))
    with pytest.raises(ValueError, match="shorter"):
        m.recover_readout(None)
    row["logits"][3] = 1 + 2.0**-30
    with pytest.raises(ValueError, match="binary32"):
        m.recover_readout(None)
    row["view"] = "mirrored"
    with pytest.raises(ValueError, match="order"):
        m.recover_readout(None)


def test_payoff_substitution(monkeypatch):
    q = "21X1011122020Y31"
    rows = [[0] * 16 for _ in range(16)]
    entry = dict(id=m.ident("train", 0), drawing=q, openings=rows, robust=[0] * 16)
    monkeypatch.setattr(m.joined, "rows", lambda *_: iter([entry]))
    assert next(m.games(None)).play("00", 0)["score"] == 0
    entry["id"] = m.ident("test", 0)
    with pytest.raises(ValueError):
        next(m.games(None))
