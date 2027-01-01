"""All integer comparisons are exact. Duplicate answers keep their multiplicity."""

import itertools

import pytest

from examples.benchmark import matched_cuts as m


def simple(actions):
    points = [[0] * 16 for _ in range(4)]
    for i, row in enumerate(points):
        row[i] = 99
    return m.comparisons(actions, points, [[0, 1, 2, 3]], 128)


def test_assignment_keeps_a_group():
    assert len(m.WRONG) == 9 and len(set(m.ORDERS)) == 24
    assert all(sum(p[i] == j for p in m.WRONG) == 3 for i in range(4) for j in range(4) if i != j)
    assert all(sum(p[i] == j for p in m.ORDERS) == 6 for i in range(4) for j in range(4))


def test_exact_signal():
    r, raw = simple([0, 1, 2, 3])
    assert (r["own"], r["other"], r["difference"]) == (99, 0, 99)
    assert r["wins"] == 12 and r["higher"] == 1 and r["ties"] == r["losses"] == 0
    assert raw[0][1][2] == [0, 0, 99, 0]
    r, _ = simple([1, 2, 3, 0])
    assert (r["own"], r["other"], r["difference"]) == (0, 33, -33)
    assert r["losses"] == 4 and r["lower"] == 1 and r["ties"] == 8


def test_repeated_answers():
    r, _ = simple([0, 0, 0, 0])
    assert r["different"] == r["numerator"] == r["varied_pairs"] == 0
    assert r["ties"] == 12 and r["own"] == r["other"] == 24.75
    r, _ = simple([0, 1, 1, 3])
    assert r["different"] == 10
    assert r["original"] == 3 * 99 and r["alternatives"] == 99
    assert r["wins"] == 8
    assert r["losses"] == 0 and r["ties"] == 4


def test_all_256_small_assignments():
    for actions in itertools.product(range(4), repeat=4):
        r, log = simple(actions)
        _, rows = log[0]
        all_values = [sum(row[b] for row, b in zip(rows, p, strict=True)) for p in m.ORDERS]
        assert sum(all_values) == 6 * (r["original"] + r["alternatives"])
        assert all_values[0] == r["original"]
        assert r["ties"] + r["wins"] + r["losses"] == 12


@pytest.mark.parametrize("labels", [[True, 0, 0, 0], [-1, 0, 0, 0], [16, 0, 0, 0], [1, 2, 3]])
def test_require_legal_labels(labels):
    with pytest.raises(ValueError):
        simple(labels)


def test_do_not_swap_the_designer_when_testing_a_challenge():
    first = [100, 500] + [0] * 14
    second = [300, 100] + [0] * 14
    row = [(first, 2), (second, 2)] + [([0] * 16, 0)] * 14
    assert m.offered([row])[0][:2] == [600, 400]
    assert m.offered([row], ["00"])[0] == [200] + [0] * 15
    assert m.offered([row], ["01"])[0] == [0, 400] + [0] * 14
    with pytest.raises(ValueError):
        m.offered([row], ["10", "11"])
    with pytest.raises(ValueError):
        m.offered([[([100] * 16, 0)] * 16])


def test_real_grouping_and_bad_groups():
    drafts = m.game.drawings()["test"]
    jobs = m.blocks(drafts)
    assert len(jobs) == 120 and sorted(itertools.chain.from_iterable(jobs)) == list(range(480))
    for pair, ids in zip(m.game.PAIRS, jobs, strict=True):
        assert [m.game.holes(drafts[i]) for i in ids] == [pair] * 4 and ids == sorted(ids)
    for bad in (drafts[:-1], drafts[1:] + [drafts[1]], m.game.drawings()["repeat"]):
        with pytest.raises(ValueError):
            m.blocks(bad)
    with pytest.raises(ValueError):
        m.comparisons([1] * 4, [[0] * 16] * 4, [[1, 1, 2, 3]], 128)


def test_fixed_input_seed():
    it = m.random_orders()
    x = next(it)
    assert x == next(m.random_orders()) and x != next(it)
    assert min(x) == 0 and max(x) == 23 and len(x) == 120
