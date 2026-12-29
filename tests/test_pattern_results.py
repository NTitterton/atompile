"""Compare the same requests in every seed, including misses and rejected patterns."""

import numpy as np
import pytest

from atompile import pattern_results as s
from nanollm.workshop import pattern_report as report


def grade_at(ticks, illegal=False):
    x = np.broadcast_to(np.asarray(ticks, dtype=np.int64), (256, 8))
    return s.c.per_load(x, illegal)


def test_integer_differences():
    # Count signs after pooling seeds, without summing signed-64-bit costs across requests.
    cases = {
        "low": grade_at([0] * 8),
        "high": grade_at([s.c.MIN] * 8, True),
        "ok": grade_at([0, 5000000] + [0] * 6),
    }
    row = dict(results=cases, selected={"x": "high", "y": "low", "z": "ok"})
    paired = s.paired([row] * 480, ["x"] * 3, ["y"] * 3)
    assert paired["worst_ticks"] > 2**63
    assert paired["worst"] == paired["mean"] == 72_000_000
    assert paired["higher"] == 480 and paired["rms"] is None
    paired = s.paired([row], ["x", "z", "y"], ["y", "y", "x"])
    assert paired["higher"] == 1 and paired["lower"] == 0 and paired["tied"] == 0
    assert paired["worst"] == 3_000_000
    assert paired["common"] == 1 and paired["rms"] == pytest.approx([5000 / 8**0.5, 0])


def test_attacks_and_ties():
    cases = {"r": grade_at([1000, 2000, 2000, 0, 0, 0, 0, 0])}
    rows = [dict(results=cases, selected={"a": "r"})] * 4
    dist = np.ones((4, 8)) / 8
    got = s.attacks(rows, "a", [0, 1, 2, 7], dist)
    assert got["informative"] == 4 and got["worst_hits"] == 2
    assert got["chosen"] == 2.25 and got["worst"] == 4
    assert got["stochastic"] == got["uniform"] == 1.125
    with pytest.raises(ValueError):
        s.attacks(rows, "a", [0] * 4, dist * 8)
    with pytest.raises(ValueError):
        s.attacks(rows, "a", [3] * 4, np.eye(8)[:4])


def test_hindsight_and_imbalance():
    values = np.zeros((4 + 255, 36), dtype="<i4")
    values[:4] = np.arange(4)[:, None] * 1000
    values[4, 0] = s.c.MIN
    panel = s.c.Panel("test", ((0,),) + ((),) * 255, values)
    orders = {k: ["0" * 16] * 480 for k in s.p.ALL}
    orders["nominal-indexed"] = ["3" + "0" * 15] * 480
    cases = s.one_site(panel, 0, orders, {0})
    assert cases == s.one_site(panel, 0, orders, {0}, True)
    assert len(cases) == 15
    sample = cases[0]
    assert s.observed(sample, "base")["illegal"]
    assert sample["selected"]["hindsight"] == "0" * 15 + "1"
    assert sample["selected"]["uniform"] == "1" * 16
    assert sample["selected"]["period-four"] == "0001" * 4
    assert s.summary(cases, ["base"])["all_eight"] == 0
    out = s.summary(cases, ["hindsight"])
    assert out["all_eight"] == 14 and out["rms"] == 0
    assert out["acceptable_poses"] == 256 * 8 * 15 - 1
    assert out["periods"]["8"] == 0
    data = dict(
        word=sample["selected"]["base"],
        id=0,
        name="base",
        local=dict(
            illegal=True,
            worst=36_000_000 * (1 + 1 / 256),
            missed=1,
            mean=36_000_000 * (1 + 1 / 2048),
        ),
    )
    report.verify_sampling([data], cases)
    with pytest.raises(ValueError):
        report.verify_sampling([data | dict(word="1" * 16)], cases)


def test_all_groups():
    w = "0" * 16
    v = "1" * 16
    proposals = {k: w for k in s.ROSTER}
    proposals["league-2731503"] = v
    responses = {w: grade_at([1000] * 8), v: grade_at([2000] * 8)}
    rows = [dict(id=i, selected=proposals, results=responses) for i in range(480)]
    draws = {k: [proposals[k]] * 480 for k in s.p.ALL}
    attacks = {k: [0] * 480 for k in s.a.TESTERS}
    probs = {k: np.full((480, 8), 1 / 8) for k in s.a.TESTERS}
    out = s.grade(rows, draws, attacks, probs)
    primary = out["primary"]
    assert primary["worst"] == 1 and primary["pairs"] == 1440
    assert primary["changed"] == 480 and primary["higher"] == 480
    assert out["players"]["league"]["worst"] == 2
    assert out["testers"]["tester-2731503"]["league"]["chosen"] == 4
    assert out["testers"]["tester-2731503"]["league"]["informative"] == 0
    assert len(out["groups"]["register"]) == 8 and len(out["groups"]["offset"]) == 4
    assert out["groups"]["register"]["0"]["differences"]["league-supervised"]["requests"] == 60
    with pytest.raises(ValueError):
        s.grade(rows[::-1], draws, attacks, probs)
    with pytest.raises(ValueError):
        s.grade(rows, draws, {}, probs)


def test_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "TABLE", tmp_path / "scores.json.gz")
    cases = [{"word": "0123" * 4, "cost": [0, 4**40]}]
    assert report.raw_table(cases, False) == report.raw_table(cases, True)
    with pytest.raises(ValueError):
        report.raw_table([], True)
