"""Check pattern and control identities without using any candidate scores."""

from itertools import product

import pytest

from nanollm.workshop import tooth_patterns as r


def test_compare_orders_after_balance():
    factors = [
        r.ring.Factor((15, 0), tuple((int(x != y), x * y) for x, y in product(range(4), repeat=2)))
    ]
    p = r.select(factors, 2, lambda s: s != "0" * 16)
    assert p == dict(name="1" * 16, misses=0, squared_ticks=1, rejected=["0" * 16])
    with pytest.raises(ValueError):
        r.select(factors, 1, lambda s: False)
    with pytest.raises(ValueError):
        r.exhaustive(factors, 16)


def test_full_code_and_perturbations():
    for j in (0, 1, 3713335466, 2**32 - 1):
        assert r.number(r.label(j)) == j
    full = "0011202321203321"
    other = {i: "0" * 16 for i in (1, 2, 4, 8)}
    best = {**other, 16: full}
    z = r.lineup(best)
    assert len(z["motion"]) == 12
    assert z["motion"]["left"] == "0112023212033210"
    assert z["motion"]["reversed"] == full[::-1]
    assert z["stationary_only"]["reset-0"] == full
    assert z["stationary_only"]["reset-15"] == full[:-1] + "0"
    assert z["motion"]["reference"] == r.ORIGINAL
    with pytest.raises(ValueError):
        r.lineup(other)
    with pytest.raises(ValueError):
        r.lineup({**best, 4: full})


@pytest.mark.parametrize("x", ["", "123", "0" * 15 + "4", "1" * 17, 1, False])
def test_names(x):
    with pytest.raises(ValueError):
        r.number(x)


def test_identities():
    original = r.assembly(r.ORIGINAL)[1]
    assert original["mass_mDa"] + 416608 == r.m.MASS
    assert r.eligible("0" * 16)
    assert not r.eligible(r.label(3713335466))
    assert r.assembly("0123" * 4)[1]["period"] == 4


def test_ticks():
    tables = [
        dict(index=i, teeth=[j], ticks=[[1, 2, 3, 4], [1, "no seat", -1, 0]])
        for i, j in enumerate([15, 0])
    ]
    vals = r.entries(tables, "1" + "0" * 14 + "3")
    assert vals == [4, 0, 2, "no seat"]
    assert r.exact_score(vals) == (1, 20)
    with pytest.raises(ValueError):
        r.exact_score([False])
