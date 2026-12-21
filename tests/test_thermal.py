"""Check thermal occupations without installing the electronic structure solver."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("thermal_audit")


def test_occupation_checks_and_internal_energy(audit):
    rec = dict(version="thermal-rks-density-v3", kb_ev_k=audit.probe.KB)
    row = dict(
        energy_ev=-1.0,
        entropy_kb=2.0,
        dispersion_ev=-0.01,
        free_energy_ev=-1.0 - 600 * audit.probe.KB,
        gap_ev=0.005,
        frontier_occupation=[2.0, 1.2, 0.8, 0],
        errors=dict(energy_ha=0, free_ha=0, particle=0, orbital=0, occupation=0, density=0),
    )
    audit.check_state(row, rec, 300)
    for item in [
        {"gap_ev": float("inf")},
        {"gap_ev": -1e-12},
        {"free_energy_ev": -1.0},
        {"entropy_kb": 0},
        {"frontier_occupation": [2.0, 0.8, 1.2, 0]},
        {"frontier_occupation": [2.01, 1.2, 0.8, 0]},
        {"errors": dict(row["errors"], density=1e-4)},
        {"errors": dict(row["errors"], energy_ha=float("nan"))},
    ]:
        with pytest.raises(ValueError, match="electronic state"):
            audit.check_state(row | item, rec, 300)
    del row["errors"]["density"]
    with pytest.raises(ValueError):
        audit.check_state(row, rec, 300)
    audit.check_state(row, rec | {"version": "thermal-rks-v1"}, 300)


def test_density_residual_includes_population_changes(audit):
    dm = np.diag([1.0, 1.0])
    d2 = np.diag([1.1, 0.975])
    lower = np.diag([1.0, 2.0])
    actual = audit.density.residual(lower, d2, dm).reshape(2, 2)
    np.testing.assert_allclose(actual, np.diag([0.1, -0.1]))
    np.testing.assert_allclose(audit.density.residual(lower, dm, dm), np.zeros(4))


def test_reject_inconsistent_stationary_history(audit):
    rec = dict(version="thermal-rks-density-v3", max_steps=80, gradient_tolerance=3e-7)
    first = [1, -1.0, 0.1, None]
    last = [2, -1.1, 1e-7, 4e-7]
    assert audit.history_ok({"inner_iterations": [first, last]}, rec)
    for bad in (
        [last],
        [],
        [first, [*last[:3], None]],
        [first, [*last[:3], 1e-4]],
        [first, [2, -1.1, 1e-5, 1e-8]],
    ):
        assert not audit.history_ok({"inner_iterations": bad}, rec)


def test_density_integrity(audit, tmp_path):
    path = tmp_path / "density.npy"
    np.save(path, np.eye(2))
    valid = audit.digest(path)
    audit.validate_density(path, valid, 2)
    with pytest.raises(ValueError, match="Invalid"):
        audit.validate_density(path, valid, 3)
    np.save(path, np.array([[1.0, 0.0], [0.1, 1.0]]))
    with pytest.raises(ValueError, match="Different"):
        audit.validate_density(path, valid, 2)
    with pytest.raises(ValueError, match="Invalid"):
        audit.validate_density(path, audit.digest(path), 2)


def test_every_outer_scf_attempt_is_accounted_for(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    outer = importlib.import_module("outer_contacts")
    keys = sorted(outer.contact.keyset() - outer.contact.profile_keys())
    assert outer.coverage(keys[:1], keys[1:]) == keys
    assert outer.coverage([], keys) == keys
    with pytest.raises(ValueError, match="rejected"):
        outer.coverage(keys[:2], keys[1:])
    with pytest.raises(ValueError, match="Incomplete"):
        outer.coverage(keys[:1], keys[2:])
    a = dict(projected_ev_a=-2.25)
    b = dict(projected_ev_a=-2.125)
    c = dict(projected_force_ev_a=-2.375)
    assert outer.compare(a, None, None) == {}
    assert outer.compare(a, None, c) == dict(fractional_minus_57_ev_a=-0.125)
    assert outer.compare(a, b, c) == dict(
        newton_minus_57_ev_a=0.125,
        fractional_minus_57_ev_a=-0.125,
        fractional_minus_newton_ev_a=-0.25,
    )


def test_potential_guess_handles_stiff_occupation_changes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    guess = importlib.import_module("thermal_guess")
    target = np.array([0.1, -0.6, 0.4])
    jac = np.diag([-30.0, -2.0, 0.1])
    states = [np.zeros(3)]
    errors = []
    for _ in range(6):
        state = states[-1]
        errors.append(target + jac @ (state - target) - state)
        states.append(guess.mix(states, errors, 0.45))
    np.testing.assert_allclose(states[-1], target, atol=1e-8)
    with pytest.raises(ValueError):
        guess.mix(states, errors, 0.45)
    identical = np.ones(4)
    np.testing.assert_allclose(
        guess.mix([identical] * 3, [np.zeros_like(identical)] * 3, 0.45), identical
    )


def test_density_difference_independent_of_coordinates(audit):
    compare = importlib.import_module("thermal_compare")
    a = np.diag([1.9, 0.1])
    b = np.diag([1.8, 0.2])
    result = compare.differences(np.eye(2), a, b, 2)
    assert result["density_difference"] == pytest.approx(np.sqrt(0.02))
    assert result["largest_occupation_difference"] == pytest.approx(0.1)
    basis = np.array([[3.0, -0.5], [0.4, 1.5]])
    inv = np.linalg.inv(basis)
    assert compare.differences(
        basis.T @ basis, inv @ a @ inv.T, inv @ b @ inv.T, 2
    ) == pytest.approx(result)
    rotated = compare.differences(np.eye(2), a, a[::-1, ::-1], 2)
    assert rotated["largest_occupation_difference"] == 0
    assert rotated["density_difference"] > 2
    with pytest.raises(ValueError, match="particle count"):
        compare.differences(np.eye(2), a, b, 3)
    with pytest.raises(ValueError, match="occupation"):
        compare.differences(np.eye(2), a, np.diag([2.1, -0.1]), 2)


def test_stopping_rule_for_mixed_potential(audit):
    compare = importlib.import_module("thermal_compare")
    first = dict(step=1, potential=2e-10, density=1e-11)
    last = dict(step=2, potential=1e-11, density=1e-11)
    assert compare.converged([first, last])
    assert not compare.converged([])
    assert not compare.converged([last])
    assert not compare.converged([first])
    assert not compare.converged([dict(first, density=float("nan")), last])
    assert not compare.converged([dict(first, potential=1e-11), last])
