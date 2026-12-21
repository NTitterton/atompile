from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import backdrive as b
from nanollm.gears import dynamics, parts
from nanollm.geometry import Atoms


def fixture():
    def part(n, r):
        phi = np.arange(n) * np.pi * 2 / n
        xyz = np.column_stack((r * np.cos(phi), r * np.sin(phi), 0.3 * np.cos(phi)))
        z = np.array([6, 1] * (n // 2))
        return parts.Rotor(f"S{n}", n, Atoms(z, xyz), np.asarray([[0, 1]]), "fixture")

    return parts.Mesh(part(8, 3), part(16, 6))


@pytest.mark.parametrize("tracks", [1, 2])
def test_swapping_axes_preserves_each_atom_and_torque(tracks):
    base = fixture()
    p = b.Program(0, 0, 79.75, -1.0, 7)
    if tracks == 2:
        p = replace(p, stagger=0.42, trim=0.02, upper_axial=1.0)
    mesh = b.oriented(base, p, 1.75)
    opposite = b.exchange(mesh)
    poses = mesh.poses(np.linspace(-1, 1, 11), 0.13, 11.25, p.axial)
    other = b.exchange_pose(mesh, poses)
    assert mesh.driver.inertia == pytest.approx(base.driver.inertia * tracks)
    assert len(opposite.driver.bonds) == tracks
    for direct, back in zip(poses, other, strict=True):
        src = mesh.place(direct)
        dst = opposite.place(back)
        for original, moved in zip(src, dst[::-1], strict=True):
            change = (original.xyz - [direct[2], 0, direct[3]]) * [-1, -1, 1]
            np.testing.assert_allclose(change, moved.xyz, rtol=0, atol=1e-12)
    if parts.LIBRARY.exists():
        assert b.check_swap(mesh, poses, 1.005).max() < 1e-8


def test_matched_reference_work_and_invalid_parameters():
    t = b.Trial("S8", -900, 50, start=2.5)
    assert (t.swap().input, t.swap().load) == ("S16", 450)
    assert t.swap().swap() == t
    assert t.reference_work == t.swap().reference_work
    p = b.Program(53, 59, 79.75, 3, 0, 0.5, upper_axial=-4)
    assert p.move(-0.25, 0.5) == b.Program(53, 59, 79.5, 3.5, 0, 0.5, upper_axial=-3.5)
    for change in [
        dict(trim=0.1),
        dict(stagger=None),
        dict(small=53.2),
        dict(span=np.nan),
        dict(register=16),
    ]:
        with pytest.raises(ValueError):
            replace(p, **change)
    for change in [dict(input="S32"), dict(load=0), dict(pitch=np.nan), dict(cold=1), dict(dt=1.0)]:
        with pytest.raises(ValueError):
            replace(t, **change)


@pytest.mark.skipif(
    not all(
        p.exists()
        for p in (
            parts.REFERENCE,
            parts.LIBRARY,
            Path(dynamics.__file__).with_name("_trajectory.so"),
        )
    ),
    reason="Need the CAD and compiled contact kernels",
)
def test_loaded_replay_matches_original_nominal_geometry():
    p = b.Program(53, 59, 79.75, 3, 0)
    t = b.Trial("S8", 900, 60, pitches=1)
    r, trace = b.run(p, t, record=True)
    assert len(trace) == 3001 and r["status"] == "completed"
    assert r["initial_phase_teeth"] == pytest.approx(0.1227, abs=0.0001)
    rev, trace = b.run(p, t.swap(), record=True)
    assert rev["status"] == "collision"
    assert trace[-1, 0] == pytest.approx(35.84, abs=0.05)
    assert rev["peak_reaction_nn"] > 40


@pytest.mark.parametrize("stagger", [0.0, 0.5, 0.833])
def test_turning_over_both_gears_preserves_their_bonds_and_reverses_motion(stagger):
    from nanollm.gears import opposed

    p = b.Program(0, 0, 79, 1.5, 7, stagger)
    base = fixture()
    pair = opposed.oriented(base, p)
    for swap in [False, True]:
        mesh = b.exchange(pair) if swap else pair
        h = -p.axial if swap else p.axial
        t = np.linspace(-0.6, 0.6, 21)
        err = np.linspace(-0.15, 0.15, 21)
        direct = mesh.poses(t, err, 11, h)
        other = mesh.poses(-t, -err, 11, h)
        for pose, reverse in zip(direct, other, strict=True):
            for first, second in zip(mesh.place(pose), mesh.place(reverse), strict=True):
                n = len(first) // 2
                # Swapping the origin changes the midpoint between the planes.
                middle = opposed.SEPARATION - 2 * p.axial if swap else opposed.SEPARATION
                np.testing.assert_allclose(
                    first.xyz[:n] * [1, -1, -1] + [0, 0, middle], second.xyz[n:], rtol=0, atol=1e-12
                )
                assert np.array_equal(first.numbers[:n], second.numbers[n:])
        assert len(mesh.driver.bonds) == 2
        if parts.LIBRARY.exists():
            np.testing.assert_allclose(
                mesh.contacts(direct),
                mesh.contacts(other) * [1, 1, -1, -1, -1, -1, 1, 1],
                rtol=1e-9,
                atol=1e-10,
            )
    for bad in [replace(p, stagger=None), replace(p, trim=0.01), replace(p, upper_axial=0)]:
        with pytest.raises(ValueError):
            opposed.oriented(base, bad)


@pytest.mark.skipif(
    not all(
        p.exists()
        for p in (
            parts.REFERENCE,
            parts.LIBRARY,
            Path(dynamics.__file__).with_name("_trajectory.so"),
        )
    ),
    reason="Need the CAD and compiled contact kernels",
)
def test_signed_work_agrees_under_rotation_of_both_tracks():
    from nanollm.gears import opposed

    p = b.Program(53, 59, 82, -6, 0, 0.5)
    t = b.Trial("S8", 900, 50, pitches=1)
    a, trace = opposed.run(p, t, record=True)
    reverse = opposed.run(p, replace(t, load=-t.load))
    assert a["status"] == reverse["status"] == "completed" and len(trace) == 2501
    for k in ["positive_work_ev", "delta_energy_ev", "load_work_ev", "peak_reaction_nn"]:
        assert a[k] == pytest.approx(reverse[k], abs=2e-7)
    assert a["initial_phase_teeth"] == pytest.approx(-reverse["initial_phase_teeth"])
