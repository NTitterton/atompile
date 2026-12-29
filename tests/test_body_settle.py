"""Residual checks for the force-guided continuation of the twist test."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def testbed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import body_settle as trial

    return trial


class Identity:
    @staticmethod
    def step(p):
        return p

    @staticmethod
    def pull(p):
        return p


def test_residual_with_flat_reported_energy(testbed):
    # A large offset makes all rounded energies the same. The residuals
    # still give an accurate direction on a positive quadratic fixture.
    mask = np.array([True, False, False])
    seed = np.array([[0.03, 0.08, 0.02], [2e-5, -1e-5, 5e-5], [4e-6, 2e-5, 2e-5]])
    coeff = np.array([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0], [1.0, 4.0, 9.0]])

    def engine(x):
        return float(-1.0e10 + 0.5 * np.sum(x * x * coeff)), -coeff * x

    out, e, f, history = testbed.settle(engine, Identity(), seed, mask, target=1e-9)
    np.testing.assert_array_equal(seed[mask], out[mask])
    assert e == engine(seed)[0]
    assert np.linalg.norm(f[~mask]) <= 1e-9
    assert history[-1] < history[0] * 1e-5
    assert len(history) <= 7
    _, _, _, again = testbed.settle(engine, Identity(), out, mask, target=1e-9)
    assert len(again) == 1


def test_dont_forgive_a_failure(testbed):
    mask = np.array([False, True])
    seed = np.full((2, 3), 0.0001)
    with pytest.raises(ValueError, match="curvature"):
        testbed.settle(lambda x: (0.0, x), Identity(), seed, mask)
    with pytest.raises(ValueError, match="local"):
        testbed.settle(lambda x: (0.0, -x), Identity(), seed * 100, mask)
    with pytest.raises(ValueError, match="Invalid"):
        testbed.settle(lambda x: (0.0, -x), Identity(), seed, mask, target=0.1)


def test_original_twist(testbed):
    s = testbed.initial
    d = json.loads(testbed.PRIOR.read_bytes())
    assert s.digest(testbed.PRIOR) == testbed.BASELINE
    assert d["script"] == s.digest(Path(s.__file__))
    assert d["search"] == s.PIN
    passed = 0
    for a in s.CASES:
        sample = d["results"][a]
        rows = sample["points"]
        assert sample["stiffness"] == s.slopes(rows)
        assert not any(row["valid"] for row in sample["stiffness"])
        for q in rows:
            assert q["valid"] == (q["mobile_norm_eV_A"] <= s.TARGET)
            assert q["final_contacts"]["lost_bonds"] == 0
            passed += q["valid"]
    assert passed == 10


def test_new_endpoints(testbed):
    s = testbed.initial
    d = json.loads(Path("reports/body-settled.json").read_bytes())
    raw = json.loads(testbed.PRIOR.read_bytes())
    assert d["original"] == testbed.BASELINE and d["script"] == s.digest(Path(testbed.__file__))
    assert d["target_eV_A"] == testbed.TARGET == s.TARGET / 20
    for key in s.CASES:
        sample = d["results"][key]
        new = sample["points"]
        old = raw["results"][key]["points"]
        assert sample["stiffness"] == s.slopes(new)
        for r, q in zip(new, old, strict=True):
            assert r["residuals_eV_A"][0] == q["mobile_norm_eV_A"]
            assert r["residuals_eV_A"][-1] == r["mobile_norm_eV_A"] <= testbed.TARGET
            assert r["iterations"] + 1 == len(r["residuals_eV_A"])
            assert r["valid"] and r["fresh_force_change_eV_A"] <= 2e-6
            assert r["fresh_energy_change_eV"] <= 2e-6 and r["maximum_refinement_A"] < 0.002
            assert r["torque_imbalance_eV_per_rad"] < 1e-5 and r["net_eV_A"] < 1e-6
            assert r["final_contacts"]["lost_bonds"] == r["final_contacts"]["inner"] == 0
            assert r["energy_drop_eV"] == q["energy_eV"] - r["energy_eV"]
        for row in sample["stiffness"]:
            assert row["relative_difference"] < 0.002
            assert row["valid"] and row["torque_eV_per_rad2"] > 0
