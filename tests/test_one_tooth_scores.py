"""Recover whole rotations and paired differences without a checkpoint."""

import numpy as np
import pytest

from atompile import one_tooth_scores as s

g, c, q = s.g, s.c, s.q


def miniature():
    # Synthetic training-grid ticks supply at least the 15 two-phase bands used here.
    rng = np.random.default_rng(2903)
    tables = []
    for _ in range(2):
        ticks = rng.integers(-2500, 2500, (c.ANGLES + 15, 38), dtype="<i4")
        ticks[16, 0] = c.MIN
        ticks[17, 0] = c.CLIP + 12
        tables.append(c.Panel("train", ((0, 15),) + ((),) * (c.ANGLES - 1), ticks))
    z = sum(c.windows(t.sums()) for t in tables)
    return tables, [q.Feedback.measure("0" * 16, c.band(z, i), 2) for i in range(15)]


def test_grade_traversal():
    tables, obs = miniature()
    rows = s.measured(tables, 1, obs, set())
    again = s.measured(tables, 1, obs, set(), True)
    assert rows == again[::-1]
    for i, row in enumerate(rows):
        _, missed, clipped, _ = s.checked(row, i + 15, obs[i], set())
        assert missed.sum() == clipped.sum() == (98 if i == 0 else 0)


def test_cost_bounds_and_overlap():
    n = 49
    row = dict(
        id=5,
        costs=[[0] * 8 for _ in range(n)],
        illegal=[False] * n,
        missed=[[0] * 8 for _ in range(n)],
        clipped=[[0] * 8 for _ in range(n)],
    )
    p = q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64))
    s.checked(row, 5, p, set())
    row["costs"][2][1] = 1
    with pytest.raises(ValueError, match="previously measured"):
        s.checked(row, 5, p, set())
    row["costs"][2][1] = 0
    row["missed"][2][1] = 1
    with pytest.raises(ValueError, match="range"):
        s.checked(row, 5, p, set())
    row["missed"][2][1] = True
    with pytest.raises(ValueError, match="integer"):
        s.checked(row, 5, p, set())


def test_pair_all_offsets():
    ids = np.arange(s.N, dtype=np.int64)
    source = {"additive": ids * s.SCALE}
    for key, offset in zip(s.GROUPS["guided/league"], [-1, 2, 5], strict=True):
        source[key] = (ids + offset) * s.SCALE
    d = s.compare(source, "guided/league", "additive")
    assert d["mean"] == 2 and d["by_seed"] == [-1.0, 2.0, 5.0]
    assert d["by_offset"] == [2] * 4 and d["by_register"] == [2] * 8
    assert d["worse"] == 480


def test_no_edit_ties():
    p = q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64))
    obs = [p] * s.N
    raw = {
        k: np.zeros((s.N, s.act.pc.width(k.split("/")[1])), dtype=np.float32) for k in s.act.PLAYERS
    }
    table = [[0] * 8 for _ in range(49)]
    records = [
        dict(id=i, costs=table, illegal=[False] * 49, missed=table, clipped=table)
        for i in range(s.N)
    ]
    picks, rates = s.act.decode(raw, obs, set(), [1] * s.N)
    checked = s.grade(records, obs, set(), picks, rates)
    assert checked["primary"]["equal"] == s.N
    assert checked["methods"]["nearest"]["optimal"] == s.N
    assert checked["methods"]["nearest"]["exact"] == 0
    assert checked["overlap"] == {"49": 480}
    picks["designs"]["keep"][12] = "2" * 16
    with pytest.raises(ValueError, match="drawing changed"):
        s.grade(records, obs, set(), picks, rates)


def test_release():
    from nanollm.workshop import one_tooth_measure as m

    if not m.OUT.exists():
        pytest.skip("Awaiting both sets of submissions and measured scores")
    doc = m.b.sweep.verify_file(m.OUT, m.digest(m.OUT))
    assert m.grade(
        doc["choices"],
        doc["observations"],
        [doc["related"][k] for k in q.ORDERS],
        root=None,
        verify=True,
        reserve=1,
    ) == m.digest(m.OUT)
