"""Separate the value of the inspected wheel, mass and sign."""

from itertools import permutations

import numpy as np
import pytest

from scripts.workshop import inspector_focus as f


def test_all_assignments():
    g = np.array(["a", "a", "b", "b", "b"])
    rng = np.random.default_rng(71071)
    q = rng.dirichlet(np.ones(8), size=5)
    loss = rng.random((5, 8))
    measured = f.score(loss, q, g)
    all_pairs = [
        float((q[list(ix)] * loss).sum() / 5)
        for ix in permutations(range(5))
        if np.array_equal(g[list(ix)], g)
    ]
    assert len(all_pairs) == 12
    assert measured["assigned"] == pytest.approx(np.mean(all_pairs), abs=1e-15)
    assert measured["own"] == pytest.approx(all_pairs[0], abs=1e-15)


def test_mass_without_drawing_information():
    q = np.eye(8)[[0, 0, 1, 1]]
    r = f.score(q, q, np.array(["a", "a", "b", "b"]))
    assert r["drawing_change"] == 0
    assert r["mass_change"] == 0.5 and r["common_minus_uniform"] == 0.375
    assert r["favorite"] == 1 and r["fixed"] == 0
    g = np.array(["a"] * 4)
    assert f.score(q, q, g)["drawing_change"] == 0.5
    assert f.score(q, q[::-1], g)["drawing_change"] == -0.5


def test_same_favorite_can_conceal_drawing_information():
    a, b, c = np.eye(8)[[0, 1, f.FIXED]]
    q = np.array([0.6 * c + 0.4 * a, 0.6 * c + 0.4 * b])
    loss = np.array([a, b])
    group = np.array(["pair"] * 2)
    r = f.score(loss, q, group)
    assert r["changes"] == r["fixed"] == r["favorite"] == 0
    assert r["drawing_change"] == pytest.approx(0.2)
    for wrong in (np.ones((2, 8)), np.ones((2, 9)) / 9, np.full((2, 8), np.nan), -q):
        with pytest.raises(ValueError):
            f.score(loss, wrong, group)


def test_rebuild_plan_from_inputs_only(monkeypatch):
    def bad(*args, **kwargs):
        pytest.fail("No new results during planning")

    monkeypatch.setattr(f.study, "report", bad)
    monkeypatch.setattr(f.study, "targets", bad)
    plan, groups, pred, q = f.prepare()
    assert pred.shape == q["league"].shape == (196, 8)
    assert len(groups) == 196
    assert plan["weights"]["league"]["total"]["favorite"] == [0, 1, 0, 0, 0, 0, 195, 0]
    assert f.PLAN.read_bytes() == f.study.p.encode(plan)


@pytest.mark.skipif(not f.RESULT.exists(), reason="Await the measured Eight Signs results")
def test_measured():
    result = f.grade(*f.prepare(), f.digest(f.study.p.REPORT))
    assert f.study.p.encode(result) == f.RESULT.read_bytes()
