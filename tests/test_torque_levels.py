"""The two bidding tracks share drawings, not individual test labels."""

import json

import numpy as np
import pytest

from atompile import torque_levels as m


def test_tasks():
    cases = json.loads(m.b.BOARD.read_bytes())["cases"]
    for split, role, n in [("bid", "direct", 4), ("forecast", "forecast", 28)]:
        q = m.questions(split, cases)
        assert [x["id"] for x in q] == [f"{role}-{j:02d}" for j in range(n)]
        assert all(set(row) == {"id", "prompt"} for row in q)
        assert all(name not in row["prompt"] for name in m.t.plan()["arms"].values() for row in q)
    assert len(list(m.inputs(cases))) == 28
    assert len({x["prompt"] for x in m.contexts(cases)}) == 112
    cases[0]["inputs"]["estimate_udeg"][0] += 1
    with pytest.raises(ValueError):
        m.questions("bid", cases)


def test_challenges_are_familiar_drawings():
    cfg = m.t.plan()
    parts = [m.identification(cfg, a, n) for a, n in m.t.jobs().values()]
    assert len(parts) == 40 and len({v["gear"] for v in parts}) == 4
    assert sum(v["known"] for v in parts) == 3
    assert sum(v["bid_case"] for v in parts) == 28
    assert all(not row["bid_case"] for row in parts if row["arm"] == "shifted" or row["known"])


def test_probabilities_round_trip(monkeypatch):
    original = json.loads(m.b.PICKS.read_bytes())["blocks"]
    rows = list(m.readouts(original))
    assert len(rows) * 16 == 34048
    monkeypatch.setattr(m.joined, "rows", lambda db, table, part: iter(rows))
    assert m.recover(None) == original
    rows[-1]["shift"] = -1
    with pytest.raises(ValueError):
        m.recover(None)
    rows.pop()
    with pytest.raises(ValueError):
        m.recover(None)


def test_distinct_frames(monkeypatch):
    a = np.zeros((m.N, 6))
    b = a.copy()
    b[-2, 2] = 1.0
    from hashlib import sha256

    frames = {"A": a, "B": b}
    names = {k: sha256(z.astype("<f8").tobytes()).hexdigest() for k, z in frames.items()}
    rows = list(m.states(dict(wheel="test", states=names), frames))
    monkeypatch.setattr(m.joined, "rows", lambda db, table, part: iter(rows))
    assert np.array_equal(m.pair(None)["B"], b)
    rows[1]["forces_eV_A"][0][1] = 2.0
    with pytest.raises(ValueError):
        m.pair(None)
    rows.reverse()
    with pytest.raises(ValueError):
        m.pair(None)


def test_manifest(tmp_path):
    with pytest.raises(ValueError):
        m.evidence(tmp_path, sha256="x" * 64)
