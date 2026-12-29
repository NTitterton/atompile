"""An independent census on six changeable teeth, including the wraparound."""

from itertools import product

import numpy as np
import pytest

from atompile import tooth_counts as t
from atompile.tooth_patterns import Factor, code, evaluate
from scripts.workshop import tooth_counts as s


def ramp(indices, step=1):
    return Factor(tuple(indices), tuple((0, (i * step) % 17) for i in range(4 ** len(indices))))


@pytest.mark.parametrize("start", [0, 2, 5, 11, 15])
def test_match_individual_scores(start):
    factors = [
        ramp((15, 0, 1)),
        ramp((2, 1, 0)),
        ramp((14, 15), 5),
        ramp((15, 0, 1), 7),
        ramp((10, 14), 13),
        ramp(()),
    ]
    terms = t.compact(factors)
    targets = [0, 1, 28, 29, 45, 1000]
    test = [(*v[:3], *([0] * 7), *v[3:4], 0, 0, 0, *v[4:]) for v in product(range(4), repeat=6)]
    direct = np.array([evaluate(factors, q)[1] for q in test])
    np.testing.assert_array_equal(t.losses(terms, np.array(test)), direct)
    got = t.below(t.split(terms, start), targets)
    assert got == [int((direct < k).sum()) * 4**10 for k in targets]
    for j in (0, 1, 10, 14, 15):
        x = code(test[123])
        result = t.deviations(terms, x)
        for digit in range(4):
            edited = list(test[123])
            edited[j] = digit
            assert result[j][digit] == evaluate(factors, edited)[1]


def test_zero_loss():
    table = t.compact([ramp([1], 0)])
    parts = t.split(table, 0)
    assert t.below(parts, [0, 1]) == [0, 4**16]
    q = t.tally(parts, [0, 1], np.zeros(33, dtype=int))
    assert q[0]["eligible"] == 0 and q[1]["eligible"] == 4**16 - 33
    with pytest.raises(ValueError, match="threshold"):
        t.below(parts, [-1])
    with pytest.raises(ValueError, match="partition"):
        t.split(table, 16)


def test_period_labels():
    cases = ["0" * 16, "3" * 16, "10" * 8, "0002" * 4, "11221011" * 2, "0" * 15 + "2"]
    rows = t.patterns([int(k, 4) for k in cases])
    assert t.periods(rows).tolist() == [1, 1, 2, 4, 8, 16]
    assert rows.tolist() == [list(map(int, k)) for k in cases]
    with pytest.raises(ValueError, match="number"):
        t.patterns([2**32])
    with pytest.raises(ValueError, match="codes"):
        t.periods(rows[:, :15])


@pytest.mark.parametrize("base", [10000, 10001, 10203, 16164863139394])
def test_ties(base):
    limits = s.thresholds(base, base - 42)
    for i in (1, 2, 3):
        v = limits[f"over_{i}pct"]
        assert 10000 * (v - 1) < base * (100 - i) ** 2 <= 10000 * v
    assert limits["better"] == base
    assert limits["optimum"] == base - 41


def test_values():
    with pytest.raises(ValueError, match="complete"):
        t.compact([Factor((), ((1, 0),))])
    with pytest.raises(ValueError, match="overflow"):
        t.compact([Factor((), ((0, 2**62),))])
    with pytest.raises(ValueError, match="boundary"):
        t.split(t.compact([ramp((i, i + 8)) for i in range(5)]), 0)


def test_three_percent_family():
    """The full count proves completeness after we exhibit this many real assignments."""
    doc = s.m.s.read(s.OUT)
    plan = s.m.s.read(s.p.PICKS)
    assert doc["input"] == s.p.digest(s.p.PICKS)
    assert doc["implementation"] == s.p.digest(s.Path(t.__file__))
    assert doc["script"] == s.p.digest(s.Path(s.__file__))
    data = s.t.restore()
    terms = t.compact(s.t.factor(r) for r in data)
    base = doc["cutoff_exclusive"]["better"]
    limit = doc["cutoff_exclusive"]["over_3pct"]
    assert doc["counts"]["better"] == dict(below=37414256, excluded=92, eligible=37414164)
    assert doc["counts"]["over_3pct"] == dict(below=256, excluded=0, eligible=256)
    name = plan["best"]["16"]["name"]
    digits = [[j for j, k in enumerate(v) if k < limit] for v in doc["single_edits"][name]["loss"]]
    assert digits == [
        [3],
        [0, 1],
        [0, 1],
        [0, 1],
        [0, 1],
        [0, 1],
        [0, 1],
        [2],
        [3],
        [3],
        [0, 1],
        [3],
        [2],
        [3],
        [2],
        [0, 1],
    ]
    a = np.array(list(product(*digits)), dtype=np.int64)
    assert len(a) == 256 and np.all(t.periods(a) == 16)
    v = t.losses(terms, a)
    assert v.max() == 15198428992534 and v.max() < limit
    assert v.min() == plan["best"]["16"]["squared_ticks"] and (v == v.min()).sum() == 1
    # Evaluate the entire Hamming-one neighborhood, retaining four choices per site here.
    r = np.tile(a[:, None, :], (1, 64, 1))
    r[:, np.arange(64), np.repeat(np.arange(16), 4)] = np.arange(64) % 4
    off, delta = s.geometry("0" * 16)
    assert np.linalg.norm(off + delta[np.arange(16), r].sum(axis=-2), axis=-1).max() < 0.048386
    d = t.losses(terms, r.reshape(-1, 16)).reshape(-1, 64)
    np.testing.assert_array_equal(
        d >= base, np.broadcast_to(np.isin(np.arange(64), [8 * 4 + 2, 9 * 4 + 2]), d.shape)
    )
    control = doc["single_edits"]["0" * 16]
    assert (np.array(control["loss"]) < base).sum() == 14
    assert np.max(control["shift_A"]) < 0.05
    for site, idx, initial, final in ((8, 234, 208427, -1127151), (9, 250, 201372, -1023953)):
        test = name[:site] + "2" + name[site + 1 :]
        reference = np.array(s.p.entries(data, name))
        updated = np.array(s.p.entries(data, test))
        assert reference[2 * idx] == initial and updated[2 * idx] == final
        assert (updated**2 - reference**2).argmax() == 2 * idx
