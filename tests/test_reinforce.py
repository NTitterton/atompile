"""Recover the two known misses without measuring a new force or child score."""

import numpy as np
import pytest

from nanollm.workshop import reinforce as n


@pytest.fixture(scope="module")
def seeds():
    return list(n.starting(n.settings()).values())


@pytest.mark.parametrize("index,expected", [(0, [425, 59, 1677]), (1, [475, 64, 1976])])
def test_chain_inventory(seeds, index, expected):
    parent, score = seeds[index]
    step, swap = n.menus(parent, True)
    value, grow = n.menus(parent, False)
    assert step == value == score
    menus = {**swap, **grow}
    assert [len(m) for m in menus.values()] == expected
    available = n.p.choices(np.array(parent["body_carbons"]))
    bound = n.p.estimate(np.array(parent["body_carbons"]), available)
    singles = {tuple(e["fill"][0]): e["estimate_A2"] for e in grow["single"]}
    for gap, x in bound.gain.items():
        assert singles[gap] == pytest.approx(x, abs=1e-10)
    for k, options in menus.items():
        assert sorted(options, key=n.rank) == options
        for e in options:
            trial = n.a.apply(parent, e)
            try:
                rotor = n.r.restore(trial)
            except n.c.Rejected:
                continue
            n.validate(parent, trial, e, rotor)
            if k == "exchange":
                assert e["added_mDa"] == 0
                assert trial["counts"] == parent["counts"]
            else:
                assert e["added_mDa"] > 0
                assert trial["counts"][0] > parent["counts"][0]
                assert e["estimate_A2"] == sum(singles[tuple(g)] for g in e["fill"])
            break
        else:
            pytest.fail(k + " has no feasible edits")
    first = menus["single"][0]
    assert first["fill"] == [[448, 449, 456, 466, 469, 472]]
    assert first["added_mDa"] == 74082


def test_pair_separation(monkeypatch):
    graph = ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6,))
    monkeypatch.setattr(n.p, "graph", lambda: graph)
    a, b, c, d = (0, 1), (2, 3), (3, 4), (4, 5)
    assert list(n.separate([a, b, c, d])) == [(a, d)]


def test_breaking_bound_stops_search(monkeypatch):
    parent = dict(
        body_carbons=[1, 2, 3, 4],
        carbon_sha256=n.a.stamp([1, 2, 3, 4]),
        pair_mDa=n.a.START,
        counts=[6, 4, 5],
    )

    class Dummy:
        part = None

        def build(self, _):
            return self

    monkeypatch.setattr(n.c, "stock", lambda: (None, Dummy()))
    monkeypatch.setattr(n, "validate", lambda *_: None)
    m = n.proposal((), ((1, 2),), 1.1)
    monkeypatch.setattr(n.p.spring, "screen", lambda _: {"score_A2": 12.0})
    with pytest.raises(ValueError, match="Optimistic"):
        n.measure(parent, m, 10.0, 1e-5)

    def fail(_):
        raise ValueError("Unrestrained mode")

    monkeypatch.setattr(n.p.spring, "screen", fail)
    assert n.measure(parent, m, 10.0, 1e-5)["error"] == "Unrestrained mode"

    def bug(_):
        raise ValueError("unplanned")

    monkeypatch.setattr(n.p.spring, "screen", bug)
    with pytest.raises(ValueError, match="unplanned"):
        n.measure(parent, m, 10.0, 1e-5)


def test_feasible_budget_and_skips(monkeypatch):
    options = [n.proposal((), ((k, k + 1),), v) for k, v in enumerate([4, 3, 1.9, 1.8, 1])]
    monkeypatch.setattr(n, "menus", lambda *_: (10, {"single": options, "double": []}))

    def attempt(parent, m, base, guard):
        if m["fill"][0][0] == 0:
            raise n.c.Rejected("imbalance")
        return dict(move=m, error=None, score_A2=12)

    monkeypatch.setattr(n, "measure", attempt)
    q = n.step(dict(carbon_sha256="x", pair_mDa=n.a.START), 10, False, n.settings())
    result = q["menu"]["single"]
    assert result["skipped"] == {"imbalance": 1, "upper bound": 3}
    assert result["solves"] == 1 and q["winner"] == 0
    q = n.step(dict(carbon_sha256="x", pair_mDa=n.a.START + 1490000), 10, False, n.settings())
    assert q["menu"]["single"]["skipped"] == {"over mass": 5}
    assert q["winner"] is None
