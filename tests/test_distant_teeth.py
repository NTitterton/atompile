"""A local optimum, a seam edit and a search that never sees the five chosen positions."""

import itertools

import numpy as np
import pytest

from atompile import distant_teeth as d


def test_ring_seam_and_inventory():
    for name in ("0123" * 4, d.START):
        singles = set(d.mutations(name, 1))
        doubles = set(d.mutations(name, 2))
        assert len(singles) == 48 and len(doubles) == 1080 and not singles & doubles
        separated = 0
        for target in doubles:
            left, right, far = d.components(name, target)
            assert left in singles and right in singles
            sites = set(d.changed(name, target))
            touching = any(sites <= set(win) for win in d.c.WINDOWS)
            assert far != touching
            separated += int(far)
        assert separated == d.FAR == 648
        for width in (0, True, 3):
            with pytest.raises(ValueError):
                list(d.mutations(name, width))
    assert d.distance(0, 15) == 1
    assert d.distance(15, 3) == 4
    with pytest.raises(ValueError):
        d.components(d.START, d.START)


def test_single_results_imply_only_safe_moves():
    words = [d.START, *d.mutations(d.START, 1)]
    left = "1" + "0" * 15
    right = "00002" + "0" * 11
    goal = "10002" + "0" * 11
    feedback = np.full((49, 2), 100, np.int64)
    feedback[words.index(left)] = [110, 60]
    feedback[words.index(right)] = [70, 120]
    assert d.propose(d.START, feedback) == (80, goal)
    assert d.propose(d.START, feedback, {int(goal, 4)}) == (100, d.START)
    feedback[words.index(right)] = [100, 100]
    feedback[words.index("0" * 15 + "2")] = [70, 120]
    assert d.propose(d.START, feedback) == (100, d.START)
    with pytest.raises(ValueError):
        d.propose(d.START, feedback[:-1])
    with pytest.raises(ValueError):
        d.propose(d.START, feedback, {0})


def test_rounding_ties_and_range():
    k = d.SCALE // 2
    assert d.divide(np.array([-k - 1, -k, k - 1, k])).tolist() == [-1, 0, 0, 1]
    with pytest.raises(ValueError):
        d.margins([[0] * 48])
    with pytest.raises(ValueError):
        d.margins([[-1] + [1] * 48])
    with pytest.raises(ValueError):
        d.probes(d.START, np.full((49, 2), 2**63, dtype=np.uint64))
    with pytest.raises(ValueError):
        d.certificate(np.zeros((49, 3), dtype=np.int64))


def test_certificate_uses_only_displayed_inputs():
    feedback = np.full((49, 5), 102 * d.SCALE, np.int64)
    feedback[0] = 100 * d.SCALE
    feedback[1] = np.array([110, 60, 110, 60, 110]) * d.SCALE
    feedback[13] = np.array([70, 120, 70, 120, 70]) * d.SCALE
    compact = d.certificate(feedback)
    assert len(compact["table"]) == 2
    assert d.solve(compact["table"]) == [("10001" + "0" * 11, 20)]
    assert d.solve(d.rounded(feedback)) == d.solve(compact["table"])


def test_every_margin_against_scalar_arithmetic():
    a = np.random.default_rng(7).integers(-45, 50, size=(7, 49))
    a[:, 0] = np.abs(a[:, 0])
    names, scores = d.margins(a)
    assert len(names) == 696
    for i, name in enumerate(names):
        entries = [(j, int(k)) for j, k in enumerate(name) if k != "0"]
        for (j, _), (k, _) in itertools.combinations(entries, 2):
            assert 4 <= abs(k - j) <= 12
        for column, row in enumerate(a):
            assert scores[i, column] == row[0] - sum(row[3 * j + k] for j, k in entries)
