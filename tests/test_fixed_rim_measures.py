"""Test the geometric screens and assignment using the published training geometry only."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nanollm.workshop import fixed_rim_measures as m


def test_sweep():
    contacts = [m.location(i) for i in range(m.N)]
    assert len(set(contacts)) == 64
    assert set(contacts).isdisjoint(m.g.placement("train", i)[:3] for i in range(64))
    assert len(m.levels()) == 36
    assert tuple(m.levels()[-2:]) == (1144, -1144)
    assert [m.turn(0, j) * 64 for j in range(512)] == list(range(1, 1024, 2))
    for i in range(64):
        turns = m.direct_positions(i, 2, True)
        assert len(turns) == 8 and sum(j % 2 for j in turns) == 4 and max(turns) < 512
    with pytest.raises(ValueError, match="Index"):
        m.turn(-1, 0)
    with pytest.raises(ValueError, match="Index"):
        m.location(64)
    with pytest.raises(ValueError, match="committed"):
        m.restorations({"1": "0" * 16, "16": "3" * 16})


def test_every_subgroup():
    doc = m.study.locked(m.WINNER)
    keys = m.program(doc["designs"]["fixed"])
    ids, words = m.restorations(keys)
    assert ids == [0, 11, 12, 13, 15]
    assert len(set(words)) == 32 and words[0] == keys["1"] and words[31] == keys["16"]
    assert words[1] == "3" + "0" * 15 and words[16] == "0" * 15 + "3"
    assert not {m.g.read(k) for k in words} & set(
        json.loads(m.study.LEDGER.read_bytes())["drift_ids"]
    )


def test_swept_arc_bound():
    rng = np.random.default_rng(948826)
    xyz = rng.uniform(-54, 54, (700, 3))
    for center, shift in [(1.59, 81.502), (-3.2, -81.401)]:
        swing = 0.14
        for r in [12.0, 32.0, 54.0]:
            outer = m.reachable(xyz, center, shift, r, swing)
            for angle in np.linspace(center - swing, center + swing, 51):
                x, y = xyz[:, :2].T
                dist = np.hypot(
                    x * np.cos(angle) - y * np.sin(angle) + shift,
                    x * np.sin(angle) + y * np.cos(angle),
                )
                assert not np.any((dist <= r + 10.2) & ~outer)


def test_identical_turn_and_reversed_load_order(monkeypatch):
    def observed(loc, turn, lag, loads, seq):
        out = np.array(
            [np.asarray(loads) + int(turn * 64) + i for i in range(len(seq))], dtype="<i4"
        )
        return out, turn, len(seq)

    def direct(w, lag, poses, loads):
        return np.asarray(loads, dtype="<i4") + int(poses * 64) + int(w[0])

    monkeypatch.setattr(m, "read_angle", observed)
    monkeypatch.setattr(m, "direct", direct)
    monkeypatch.setattr(m.t, "lag_grid", lambda: np.zeros(3))
    job = dict(
        site=2,
        span_mA=81500,
        axial_mA=-5750,
        register=2,
        words=["0" * 16, "1" * 16],
        main=["0" * 16],
    )
    run, n = m.sample(job, m.levels(), False, 1)
    second, matches = m.sample(job, m.levels(), True, 1)
    assert second.tobytes() == run.tobytes()
    assert n == matches and n["total"] == 9 * 36 and n["curves"] == 1024
    assert run[1, -1, -1] == -1144 + 1023 + 1


def test_assembly_pilot():
    if not m.t.parts.LIBRARY.exists() or not m.t.parts.REFERENCE.exists():
        pytest.skip("Need the checked engine and local gear coordinates")
    # Reference-geometry angles and old torques only.
    words = ["0" * 16, "3000000000033303", "0000033003303303"]
    seq = np.asarray([m.c.ring.digits(m.g.read(w)) for w in words])
    lag = m.t.lag_grid()
    loads = m.c.torques("train")
    for turn in (0, 4.25, 11.75):
        ans, poses, k = m.read_angle(m.g.PILOT, turn, lag, loads, seq)
        assert 1 <= k <= 3
        for j, w in enumerate(words):
            full = m.direct(w, lag, poses, loads)
            assert m.f.compare(full, ans[j])["maximum_ticks"] <= 1


def test_plan():
    if not m.PLAN.is_file():
        pytest.skip("Awaiting the complete physical roster")
    info = json.loads(m.PLAN.read_bytes())
    assert info["source"] == m.identity()
    assert info["designs"] == m.WINNER
    assert len(info["jobs"]) == 64
    assert all(
        v["mass_mDa"] == 115570736 and v["total_change_A"] <= 0.05
        for v in info["geometries"].values()
    )
    assert all(sorted(set(row["main"] + info["subsets"])) == row["words"] for row in info["jobs"])
    assert set(info["geometries"]) == {key for row in info["jobs"] for key in row["words"]}
