import numpy as np
import pytest

from nanollm.gears import force_probe, stationary
from nanollm.geometry import Atoms
from nanollm.lammps import Simulator


def test_spring_factor_and_projected_gradient():
    rng = np.random.default_rng(31415)
    x = rng.standard_normal((11, 3))
    clamps = np.arange(11) % 4 == 0
    edges = [(i, i + 1) for i in range(10)]
    mat = stationary.springs(x, edges, [(1, 4), (7, 9)], clamps)
    change = stationary.Transform(mat)
    a = rng.standard_normal(sum(~clamps) * 3)
    b = rng.standard_normal(len(a))
    assert np.allclose(a @ change.step(b), change.pull(a) @ b)
    assert np.isclose(change.step(b) @ mat @ change.step(b), b @ b)
    target = x.copy()
    target[~clamps] += 0.5

    def force(p):
        delta = (p[~clamps] - target[~clamps]).ravel()
        gradient = np.ones_like(p)
        gradient[~clamps] = (mat @ delta).reshape(-1, 3)
        return 0.5 * delta @ mat @ delta, -gradient

    stats, pos, force_at, history = stationary.solve(force, x, clamps, change)
    assert np.array_equal(pos[clamps], x[clamps])
    assert stats["converged"] and np.allclose(pos, target)
    assert stats["evaluations"] == len(history)
    assert np.all(force_at[clamps] == -1)
    with pytest.raises(ValueError):
        stationary.springs(x, [(0, 11)], [], clamps)
    with pytest.raises(ValueError):
        stationary.springs(x, [], [], ~np.zeros(11, dtype=bool))


def test_radial_energy_derivative():
    for r in [1.3, 1.311]:
        records = {
            q: dict(energy=4 * q * q + 2 * q, force=-8 * q - 2) for q in force_probe.distances(r)
        }
        result = force_probe.gradients(records, r)
        assert max(abs(c["force_error_ev_a"]) for c in result["checks"]) < 1e-8
    with pytest.raises(ValueError):
        force_probe.distances(0.9)
    with pytest.raises(ValueError):
        force_probe.script(3, 1, np.array([1.0, 1.0, 0.0]), [0.05])


def test_force_library_neighbor_refresh_and_energy():
    if not stationary.SHARED.is_file():
        pytest.skip("Build the optional shared LAMMPS library")
    try:
        sim = Simulator.local()
    except FileNotFoundError:
        pytest.skip("Build LAMMPS for integration checks")
    molecule = Atoms(np.array([6, 1]), np.array([[0.0, 0.0, 0.0], [0.0, 1.1, 0.0]]))
    other = Atoms(molecule.numbers, molecule.xyz + [3.6, 0, 0])
    pos = np.vstack((molecule.xyz, other.xyz))
    with stationary.forces(sim, (molecule, other)) as engine:
        initial, force = engine.compute(pos)
        shift = np.zeros_like(pos)
        shift[2:, 0] = 1.0
        displaced, _ = engine.compute(pos + shift * 1.3)
        assert not np.isclose(displaced, initial, rtol=1e-6, atol=1e-6)
        energies = [engine.compute(pos + d * 1e-4 * shift)[0] for d in (-1, 1)]
        assert np.isclose((energies[0] - energies[1]) / 2e-4, force[2:, 0].sum(), atol=1e-6)
        restored, repeated = engine.compute(pos)
        assert np.allclose(repeated, force) and np.isclose(restored, initial)
        with pytest.raises(ValueError):
            engine.compute(pos + 7.0)


def test_shaft_fit_retains_strain_but_factors_out_rotation():
    import runpy
    from pathlib import Path

    report = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/anchor_report.py"))
    center = np.array([77.0, 0.0, 1.3])
    x = np.array([[2.0, 5.0, 0.0], [0.0, -1.0, 0.0], [-3.0, 0.0, 1.0], [1.0, 1.0, 1.0]]) + center
    drift = np.array([0.03, 0.2, -0.7])
    y = (
        (x - center) @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        + center
        + drift
    )
    fit = report["motion"](x, y, center)
    assert fit["angle_deg"] == pytest.approx(90)
    assert fit["translation_angstrom"] == pytest.approx(drift)
    assert fit["rms_after_fit_angstrom"] < 1e-10
    y[-1, 0] += 0.2
    assert report["motion"](x, y, center)["maximum_after_fit_angstrom"] > 0.05
    bonds = np.array([[0, 1], [1, 2]])
    numbers = np.array([6, 6, 1])
    stats = report["bond_changes"](bonds, x, y, numbers)
    assert stats["CC"]["beyond_cutoff"] == 1
    assert stats["CH"]["rms_change_angstrom"] < 1e-10
    with pytest.raises(ValueError, match="Repeated"):
        report["bond_changes"](np.vstack([bonds, [1, 0]]), x, y, numbers)
