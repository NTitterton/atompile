"""Check one-trial decisions and exact geometry before any hidden cost is used."""

import itertools

import numpy as np
import pytest

from atompile import pair_trial as g

q, c = g.q, g.c


def fixture():
    rng = np.random.default_rng(219)
    sites = ((0, 1, 14, 15), (0, 15), (2, 3, 5), (8,), *((),) * (c.ANGLES - 4))
    ticks = rng.integers(-100, 100, (sum(4 ** len(s) for s in sites), 38), dtype="<i4")
    ticks[-1, -1] = c.MIN
    ticks[-2, -2] = c.CLIP + 1
    panel = c.Panel("train", sites, ticks)
    terms = c.windows(panel.sums())
    p = q.Feedback.measure("3210022101120013", c.band(terms, 15), 1)
    return p, terms, panel


def test_complete_neighborhood():
    p, _, _ = fixture()
    seq = g.catalog(p.draft)
    assert not seq.flags.writeable and len(np.unique(seq, axis=0)) == 1129
    changes = seq != p.start
    assert np.count_nonzero(changes[0]) == 0 and np.all(changes[1:49].sum(1) == 1)
    assert np.all(changes[49:].sum(1) == 2)
    for row, diff in enumerate(changes[49:], 49):
        i, j = np.flatnonzero(diff)
        assert (row < g.KNOWN) == (4 <= j - i <= 12)
    alts, cols = g.order(p)
    assert sorted(cols) == list(range(432))
    for action, (i, d, a, b) in enumerate(
        itertools.product(range(16), range(3), range(3), range(3))
    ):
        j = (i + 1 + d) % 16
        word = seq[g.KNOWN + cols[action]]
        assert word[i] == alts[i, a] and word[j] == alts[j, b]
        assert int(g.WORDS[action % 27]) == 10 + 9 * d + 3 * a + b
    assert len(set(g.WORDS)) == 35


@pytest.mark.parametrize("phases", [1, 2])
def test_every_word_from_signed_angles(phases):
    p, terms, panel = fixture()
    seq = g.catalog(p.draft)
    direct = g.direct(panel, seq)
    for k in (0, 17, 696, 697, 1005, 1128):
        np.testing.assert_array_equal(direct[0, k], c.square(panel.at(q.encode(seq[k]))).sum(0))
    probe = q.Feedback(p.draft, phases, phases * p.costs)
    ban = {int(seq[k] @ q.WEIGHTS) for k in (0, 1, 700)}
    predicted, invalid = g.guess(probe, ban)
    actual, blocked, missed, clipped = g.score_band(probe, ban, terms * phases, direct * phases, 15)
    assert blocked.sum() == 3 and np.array_equal(invalid, blocked)
    assert np.array_equal(predicted[:697], actual[:697])
    assert not np.array_equal(predicted[697:], actual[697:])
    assert np.all(actual[blocked] > probe.fine)
    assert missed.sum() == clipped.sum() == 1129 * phases
    damaged = direct * phases
    damaged[0, -1, -1] += 1
    with pytest.raises(ValueError, match="signed"):
        g.score_band(probe, ban, terms * phases, damaged, 15)
    damaged[0, -1, -1] -= 1
    damaged[0, 55, 31] += 1
    altered = terms * phases
    with pytest.raises(ValueError, match="signed"):
        g.score_band(probe, ban, altered, damaged, 15)


def test_correction_uses_physical_words_and_matching_grid():
    p, _, _ = fixture()
    base = g.guess(p, set())[0][697:]
    values = np.array([base * 0 + j for j in [4, -8, -2, 15, 3, 2, 5, 9]])
    corrections = g.corrected(base, values[:7], 1)
    assert (corrections["nearest"] == base + 4).all()
    assert (corrections["median"] == base + 3).all()
    corrections = g.corrected(2 * base, values, 2)
    assert (corrections["nearest"] == 2 * base + 8).all()
    assert (corrections["median"] == 2 * base + 7).all()
    with pytest.raises(ValueError):
        g.corrected(base, values[:7], 2)
    train = g.game.requests("train")
    ids = g.neighbors(train[0], train, leave_out=True)
    assert len(ids) == 7 and all(train[j].register == 0 and j >= 128 for j in ids)
    assert ids[0] == 128
    ids = g.neighbors(q.TEST[16], train, leave_out=False)
    assert len(ids) == 8 and all(train[j].register == q.TEST[16].register for j in ids)


def test_ties_fall_back_to_additive_decision():
    p, _, _ = fixture()
    _, idx = g.order(p)
    seq = g.catalog(p.draft)[g.KNOWN + idx]
    v = np.zeros((432, 8), dtype=np.int64)
    v[:, 0] = 10
    v[10, 1:] = 1
    v[80, 1:] = 2
    idx = g.choose(v, seq)
    z = g.prior(v.max(1)[None], 1)[0]
    assert g.best(z, v, seq) == idx
    z[80] += 1.0
    assert g.best(z, v, seq) == 80
    z[1] = np.nan
    with pytest.raises(ValueError):
        g.best(z, v, seq)
    v[88, 0] = 9
    assert g.choose(v, seq) == 88


def test_worst_gain_and_capped_tester_bonus():
    costs = np.full((1, 432, 8), 100, dtype=np.int64)
    costs[0, 0] = [90, 0, 0, 0, 0, 0, 0, 85]
    costs[0, 1] = [101, 0, 0, 0, 0, 0, 0, 0]
    values = g.gains(costs, np.array([100]))
    assert list(values[0, 0]) == [20, 30, 30, 30, 30, 30, 30, 25]
    assert not values[0, 1:].any()
    assert np.all(values.min(2) == 2 * np.maximum(0, 100 - costs.max(2)))


def test_visible_information():
    from nanollm.workshop import pair_trial_inputs as inputs

    p, _, _ = fixture()
    pred, _ = g.guess(p, set())
    query = g.prompt(inputs.b.TRAIN[4], p, pred)
    assert p.draft in query and len(query.splitlines()[-2].split()) == 16
    assert inputs.settings()["controls"] == list(g.BASELINES)
    if inputs.TRAIN.exists():
        note = inputs.b.sweep.verify_file(inputs.TRAIN, inputs.digest(inputs.TRAIN))
        assert note["protocol"] == inputs.PIN and note["source"] == inputs.source()
        assert note["drawings"] == 1024 * 1129
        assert note["readings"] == 1024 * 1129 * 8 * c.ANGLES
        assert note["controls"]["oracle"]["taken"] >= note["controls"]["additive"]["taken"]
