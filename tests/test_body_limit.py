"""Check the units, graph reductions and bounds against small exhaustive cases."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from nanollm.workshop import body_limit as b


def test_hydrogens():
    st = b.stock()
    driver, body = b.cuts.stock()
    assert st.mass == 136335168
    assert len(st.free) == 3100
    assert len(st.first) == 13823
    assert len(st.second) == 36598
    assert (st.mid < 0).sum() == 36
    assert np.array_equal(st.ids, body.sites)
    source = b.cuts.circles()
    made = 0
    for params in source:
        if made >= 5:
            break
        try:
            ids = body.project(params)
            cut = body.build(ids)
        except b.cuts.Rejected:
            continue
        rm = np.isin(st.ids, ids)
        ii, jj = b.incidence(st)
        absent = np.bincount(jj[rm[ii]], minlength=len(st.edges)) > 0
        loss = len(ids) * b.UNIT - 2 * b.H * absent[: len(st.first)].sum()
        assert st.mass - loss == b.cuts.mass(driver.atoms) + b.cuts.mass(cut.part.atoms)
        new = cut.part
        _, first, second = b.springs.edges(new.atoms.numbers, new.bonds)
        # This drawing has no editable carbon centers on a duplicated path.
        assert len(st.edges) - absent.sum() == len(first) + len(second)
        made += 1
    assert made == 5


def test_paths_and_rounding():
    z = np.array([[0, 1], [0, 2], [1, 3], [2, 3]])
    assert b.centers(4, z, np.array([[0, 3], [1, 2]])).tolist() == [-1, -1]
    a = np.array([[0, 1], [1, 2]])
    w = np.array([[0, 2]])
    assert b.centers(3, a, w).tolist() == [1]
    with pytest.raises(ValueError, match="two-hop"):
        b.centers(3, a, np.array([[0, 1]]))
    state = b.Stock(
        x=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0]]),
        free=np.array([1]),
        hub=np.array([True, False, False]),
        rim=np.array([False, False, True]),
        first=a,
        second=w,
        mid=np.array([1]),
        ids=np.array([1]),
        mass=100,
    )
    v = np.array([[0.0, 0.0, 0.0], [0.05, 0.05, 0.0], [1.0, 1.0, 0.0]])
    costs, ceiling = b.exact_costs(state, v)
    exact = [Fraction.from_float(0.05) ** 2 * 2, (1 - Fraction.from_float(0.05)) ** 2, Fraction(0)]
    assert [int(p * b.SCALE) for p in exact] == costs.tolist()
    assert 0 <= ceiling - sum(exact) * b.SCALE < 2
    a0 = b.problem(state, v)
    assert a0.u.tolist() == [0, 0, 0] and a0.v.tolist() == [0, 1, 2]
    v[0, 0] = 1e-17
    with pytest.raises(ValueError, match="clamps"):
        b.exact_costs(state, v)


def test_compare_every_possible_removal():
    # Two direct bonds and one spring passing through the central atom.
    u = np.array([0, 1, 1, 2, 0, 1, 2])
    v = np.array([0, 0, 1, 1, 2, 2, 2])
    cost = np.array([740, 390, 677], dtype=np.int64)
    problem = b.Bound(3, 3, 2, u, v, cost, int(cost.sum()), 13500)
    for rate in (1, 211, 502, 780, 2000):
        result, amount, _ = problem.solve(rate)
        checks = []
        for selection in product((False, True), repeat=3):
            removed = np.array(selection)
            lost = b.masked(problem, removed)
            w = removed.sum() * b.UNIT - 2 * b.H * lost[:2].sum()
            checks.append(
                (3 - removed.sum()) * rate
                + cost[lost].sum()
                + lost[:2].sum() * (2 * b.H * rate // b.UNIT)
            )
            if w >= problem.required:
                assert cost[~lost].sum() * b.UNIT <= result["numerator"]
        assert min(checks) == result["flow"]
        assert b.select(problem)[0]["numerator"] <= sum(cost) * b.UNIT
        # Losing payments can only weaken the certificate.
        smaller = problem.cert(rate, amount // 2)
        assert smaller["numerator"] >= result["numerator"]
        with pytest.raises(ValueError, match="Infeasible"):
            problem.cert(rate, np.full_like(amount, rate))
        with pytest.raises(ValueError, match="allocation"):
            problem.cert(rate, amount.astype(float))
    with pytest.raises(ValueError, match="price"):
        problem.solve(2**31)


def test_weighted_trial_field():
    st = b.stock()
    _, v = st.original()
    fields = b.Field(st)
    go = fields.equilibrium(np.zeros(len(st.edges)))
    np.testing.assert_allclose(v, go, atol=1e-11, rtol=0.0)
    exact = b.problem(st, b.rounded(st, v))
    assert exact.required == 13_633_517
    control, charges, removed = exact.solve(91_834)
    result = exact.cert(91_834, charges)
    assert result["numerator"] == control["numerator"]
    assert 461 < result["numerator"] / result["denominator"] < 463
    assert len(removed) == 3100
    with pytest.raises(ValueError, match="convex"):
        fields.equilibrium(np.full(len(st.edges), 1.1))
