"""Rotation exclusions, the one-edit vocabulary and the training objective."""

import random

import numpy as np
import pytest

from atompile import launch_repair as g


def test_cyclic_distance_direct_count():
    words = ["0000000000000001", "3320013120321030", "0303013101123110", "0023002011220132"]
    values = np.array([v for w in words for v in g.spins(w)], dtype=np.uint32)
    direct = [w[j:] + w[:j] for w in words for j in range(16)]
    rng = random.Random(2101)
    for w in [
        *direct,
        *g.edits(words[2]),
        "0000000030300001",
        "3333333333333333",
        *(g.screen.name(rng.getrandbits(32)) for _ in range(128)),
    ]:
        n = min(sum(x != y for x, y in zip(w, c, strict=True)) for c in direct)
        assert g.near(values, g.screen.number(w)) == (n <= 2)
    for a in (0, 1, 2, 3, 4, 16):
        # One changed digit may flip two bits. Count only a single tooth.
        assert g.near(np.zeros(1, dtype=np.uint32), g.screen.number("3" * a + "0" * (16 - a))) == (
            a <= 2
        )


def test_legal_change_order():
    draft = "3210" * 4
    options = g.edits(draft)
    assert options[0] == draft and len(set(options)) == 49
    for i, x in enumerate(options[1:]):
        tooth, digit = g.action(draft, i)
        assert int(x[tooth]) == digit and draft[tooth] != x[tooth]
        assert sum(a != b for a, b in zip(x, draft, strict=True)) == 1
        if i % 3:
            assert digit > int(options[i][tooth])
    for i in (-1, True, 48):
        with pytest.raises(ValueError):
            g.action(draft, i)
    assert len(g.trials("inputs", 511)) == 49
    assert list(g.trials("inputs", 512)) == [0]
    assert list(g.trials("answers", 512)) == list(range(1, 49))
    with pytest.raises(ValueError):
        g.trials("answers", 511)


def outcome(p, spare=0):
    return g.screen.Outcome(p, spare, "c" * 64)


def test_report_and_teacher():
    r = outcome(1 << 127 | 1)
    text = g.prompt("0" * 16, r)
    assert "0 speed moving +: 1000000000000000" in text
    assert "7 torque rest -: 0000000000000001" in text
    assert g.points(r) == [1, 0, 0, 0, 0, 0, 0, 1]
    observed = [outcome(255)] + [outcome(254)] * 48
    observed[1] = outcome(255 - 1 + (3 << 8))
    observed[2] = outcome(511)
    observed[3] = outcome(511, 1)
    observed[4] = observed[3]
    assert g.teacher(observed) == 2
    with pytest.raises(ValueError):
        g.teacher(observed[:-1])


def test_bonus_bound_and_signs():
    d = np.zeros((2, 48, 8), dtype=np.int64)
    d[0, 3] = [4, -2, 0, 0, 0, 0, 0, 0]
    d[1, 0] = [-4, 3, 0, 0, 0, 0, 0, 0]
    want = g.payoffs(d)
    assert list(want[0, 3]) == [6, 2, 4, 4, 4, 4, 4, 4]
    assert np.all(want[1] == 0)
    for x in (d + 19, d.astype(float), d[:, :46]):
        with pytest.raises(ValueError):
            g.payoffs(x)


def test_prior_does_not_pool_different_originals():
    words = ["".join(str((int(c) + i) % 4) for c in g.screen.name(i // 4)) for i in range(512)]
    values = np.zeros((512, 48, 8), dtype=np.int64)
    values[::4, 1, 0] = 4
    values[2::4, 2, 0] = 4
    table = g.prior(words, values)
    assert g.suggest(table, "0" * 16) == 1 and g.suggest(table, "2" * 16) == 2
    assert table["count"][0][0] == [0, 128, 128, 128]
