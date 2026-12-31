"""All-start preservation and whole-design pairing, including failed edits and draws."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from atompile import protected_results as q

p = q.p


def test_summary_keeps_ties_and_failures():
    board = [p.compare(5, k) for k in [5, 13, 10, 1, 63, 59]]
    summary = q.summary(board)
    assert summary["wins"] == 2 and summary["protected"] == 5
    assert summary["improved"] == 3 and summary["worse"] == 1 and summary["flat"] == 2
    assert summary["improved_but_broke"] == 1 and summary["signed"] == 7
    assert summary["total_recovered"] - summary["total_broken"] == summary["signed"]
    assert summary["total_recovered"] + summary["total_broken"] == summary["changes"]
    board[0]["wins"] = 1
    with pytest.raises(ValueError):
        q.summary(board)


def test_keep_largest_protected_change():
    # Large gains cannot compensate for even one broken start.
    bits = [((1 << 120) - 1) ^ 1] * 48
    bits[28] = 1 | 2 | 4
    bits[39] = bits[28]
    bits[0] = 3
    records, best = q.full_stats(1, bits)
    assert best == 28 and records[28]["protected"] == 2
    assert records[2]["wins"] == 0
    with pytest.raises(ValueError):
        q.full_stats(0, bits[:47])


def test_bootstrap_matches_raw_resampling():
    gaps = np.array([[1, 0, 1], [1, -1, 0], [-1, 1, 0], [1, 0, 0], [0, 1, 0]], dtype=np.int64)
    n = len(gaps)
    cfg = p.SAMPLING
    gen = np.random.default_rng(cfg["seed"])
    sampled = gen.integers(0, n, size=(cfg["draws"], n))
    expected = np.percentile(
        gaps[sampled].mean(1), cfg["interval"], axis=0, method="inverted_cdf"
    ).T
    np.testing.assert_array_equal(expected, q.resample(gaps))
    for items in (gaps.ravel(), gaps.astype(float), gaps * 2, gaps[:0]):
        with pytest.raises(ValueError):
            q.resample(items)


def test_joint_counts():
    scores = {
        k: [p.compare(0, b) for b in v]
        for k, v in dict(a=[1, 0, 0, 1, 1], b=[0, 1, 0, 0, 1]).items()
    }
    ab, ba = q.contrasts(scores, [("a", "b"), ("b", "a")]).values()
    assert ab["left_only"] == 2 and ab["right_only"] == 1
    assert ab["both"] == ab["neither"] == 1 and ab["rate"] == 0.2
    assert ba["rate"] == -0.2
    assert ba["interval"] == [-x for x in ab["interval"][::-1]]
    assert q.contrasts(scores, [("a", "b")], bootstrap=False)["a-minus-b"]["interval"] is None
    scores["a"][0]["wins"] = True
    with pytest.raises(ValueError):
        q.contrasts(scores, [("a", "b")])


def test_complete_synthetic_panel(monkeypatch):
    n = 4
    monkeypatch.setattr(p, "N", n)
    plan = dict(drafts=[p.s.name(i) for i in range(n)])

    def result(x):
        return p.s.Outcome(x, 0, "0" * 64)

    before = [[result(1)] for _ in range(n)]
    alternatives = [[result(3), result(7 if i < 2 else 6)] + [result(0)] * 46 for i in range(n)]
    act = {k: [int(k == "prior")] * n for k in p.METHODS}
    ballot = {"actions": {mode: deepcopy(act) for mode in p.MODES}}
    report, raw = q.grade(plan, before, alternatives, ballot)
    assert report["primary"]["rate"] == 0.5 and report["primary"]["count"] == 2
    assert report["strict_wins"] == 6 and report["best_protected_starts"] == 6
    assert report["uniform_random"]["wins"] == 6 / 48
    assert raw["best_protected_action"] == [1, 1, 0, 0]
    assert report["methods"]["observed"]["prior"]["improved_but_broke"] == 2
    for bad in (True, -1, 48, 0.0):
        ballot["actions"]["observed"]["prior"][0] = bad
        with pytest.raises(ValueError):
            q.grade(plan, before, alternatives, ballot)


def test_measured():
    if not p.REPORT.is_file():
        pytest.skip("Only after all 98,304 alternatives")
    from atompile import neighbor_results as read

    result = json.loads(p.REPORT.read_bytes())
    assert result["study"] == p.PIN
    assert result["population"] == 2048
    assert result["launches"] == 128 * 100352
    grades = result["methods"]["observed"]
    assert set(grades) == set(p.METHODS)
    assert all(v["wins"] <= result["best_protected_wins"] for v in grades.values())
    assert result["primary"]["count"] == grades["league"]["wins"] - grades["prior"]["wins"]
    raw = read.archive(q.TAPE, result["archive"], q.LIMIT)
    assert p.g.stamp(raw) == result["payload"]
    assert (
        sum(b == 0 and a > 0 for row in raw["alternatives"] for a, b in row)
        == result["strict_wins"]
    )
    assert all(len(row) == 48 for row in raw["alternatives"])
