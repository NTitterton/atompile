"""Check ring closure, repeated teeth, constrained search and exact arithmetic."""

from itertools import islice, product
from random import Random

import pytest

from atompile import tooth_patterns as t


def tables():
    rng = Random(92025)
    result = [t.Factor((), ((1, 2**80),))]
    for i in range(16):
        sites = tuple((i + j) % 16 for j in (0, -1, 2))
        result.append(
            t.Factor(sites, tuple((rng.randrange(2), rng.randrange(99)) for _ in range(64)))
        )
    return result


def brute(factors, period):
    values = []
    for short in product(range(4), repeat=period):
        seq = short * (16 // period)
        m = z = 0
        for row in factors:
            key = sum(seq[j] * 4**i for i, j in enumerate(reversed(row.sites)))
            a, b = row.costs[key]
            m += a
            z += b
        values.append((m, z, int("".join(map(str, seq)), 4)))
    return sorted(values)


@pytest.mark.parametrize("period", [1, 2, 4, 8])
def test_against_enumeration(period):
    data = tables()
    want = brute(data, period)
    n = len(want) if period <= 4 else 3
    for rev in [False, True]:
        assert list(islice(t.ordered(data, period, rev), n)) == want[:n]


def test_close_the_ring():
    # At sites 15 and 0 only one pair succeeds, even at huge squared loss.
    pair = tuple(
        (0, 2**128) if (x, y) == (3, 1) else (1, 0) for x, y in product(range(4), repeat=2)
    )
    cross = t.Factor((15, 0), pair)
    for reverse in [True, False]:
        best = next(t.ordered([cross], 16, reverse))
        assert best == (0, 2**128, 4**15 + 3)
        assert next(t.ordered([cross], 1, reverse)) == (1, 0, 0)
        assert next(t.ordered([cross], 2, reverse)) == (0, 2**128, int("13" * 8, 4))


def test_resolve_ties_after_rejecting_first_candidates():
    tied = list(islice(t.ordered([], 16, True), 12))
    assert tied == [(0, 0, i) for i in range(12)]
    assert list(t.ordered([], 1)) == [(0, 0, int(str(k) * 16, 4)) for k in range(4)]
    assert t.code(t.digits(2**32 - 1)) == 2**32 - 1


def test_two_orders():
    for p in [1, 2, 4, 8, 16]:
        assert next(t.ordered(tables(), p)) == next(t.ordered(tables(), p, True))


@pytest.mark.parametrize(
    "sites,costs",
    [
        ((True,), ((1, 0),) * 4),
        ((16,), ((1, 0),) * 4),
        ((0, 0), ((1, 0),) * 16),
        ((0,), ((1, 0),) * 3),
        ((), ((1.0, 2),)),
        ((), ((1, -1),)),
        ((), ((1,),)),
    ],
)
def test_invalid(sites, costs):
    with pytest.raises(ValueError):
        t.Factor(sites, costs)


def test_bad_order_and_domain():
    for x in [True, 1.0, -1, 2**32]:
        with pytest.raises(ValueError):
            t.digits(x)
    for p in [0, True, 1.0, -1, 6, 32]:
        with pytest.raises(ValueError):
            next(t.ordered([], p))
    with pytest.raises(ValueError):
        t.minimize([], [1, 1])
    with pytest.raises(ValueError):
        t.minimize([], [1, 0], (4,))
    with pytest.raises(ValueError):
        t.code([False] * 16)
