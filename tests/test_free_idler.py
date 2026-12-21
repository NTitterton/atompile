"""Check both torques on the idler, the output support, energy and stopping rules."""

import math
from dataclasses import replace

import numpy as np
import pytest

from nanollm.gears.parts import LIBRARY, REFERENCE, Rotor, cad, rotate
from nanollm.geometry import Atoms
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.transmission import free_idler as fi

needs_native = pytest.mark.skipif(
    not LIBRARY.exists() or not fi.LIBRARY.exists(), reason="Compile the gear integrators"
)


def fixture(cold):
    def part(teeth, phi, sites):
        xyz = rotate(np.array(sites, dtype=float), -phi)
        atoms = Atoms(np.full(len(xyz), 6, dtype=int), xyz)
        return Rotor(str(teeth), teeth, atoms, np.empty((0, 2), int), "test")

    layout = fi.Layout(edits=(0, 0, 0), spans=(80.0, 141.0), shifts=(0.0, 0.0), clocks=(0, 0))
    start = fi.Start(cold=cold, load=-1620 if cold else 1620)
    b = math.pi + math.pi / 16
    c = math.pi + math.pi / 16 * (0.5 - b / (math.pi / 8))
    a = part(8, 0, [[27.0, 0.0, 0.0]])
    middle = part(16, b, [[-50.0, 0.2, 0.1], [50.0, -0.1, 0.05]])
    last = part(32, c, [[-88.0, 0.3, 0.15]])
    disk = part(32, 0, [[30.0, 0.0, 0.0], [-30.0, 0.0, 0.0]])
    return fi.assemble((a, middle, last), disk, layout, start)


def test_idler_angle_and_inertia_are_shared():
    m = fixture(False)
    a, b, c = m.train.angles
    pa, pb, pc = m.train.periods
    assert a / pa + (b - math.pi) / pb == pytest.approx(0.5)
    assert b / pb + (c - math.pi) / pc == pytest.approx(0.5)
    assert np.allclose(m.train.start_angles([0.1, 0.07]), [a, b + 0.1 * pb, c - 0.03 * pc])
    assert m.size == 6
    assert m.inertia[0] == pytest.approx(
        (m.train.rotors[0].inertia + m.disk.inertia) * fi.INERTIA_CONVERSION
    )
    placed = m.place(m.train.angles, travel=0.2)
    assert placed[2].xyz[0, 0] == pytest.approx(141.0 + 80.0 + 0.2 - 88)
    assert np.allclose(placed[3].xyz[:, 2], -100)
    with pytest.raises(ValueError):
        fi.assemble(m.train.rotors, None, m.layout, m.train.duty)
    with pytest.raises(ValueError):
        fi.assemble(m.train.rotors[::-1], m.disk, m.layout, m.train.duty)


def test_invalid_installation_or_duty():
    for d in [
        dict(start=8),
        dict(dx1=0.251),
        dict(dz2=-0.901),
        dict(pitch=0),
        dict(cold=1),
        dict(load=float("inf")),
        dict(support=9),
    ]:
        with pytest.raises(ValueError):
            fi.Start(**d)
    for d in [dict(wheel="heavy"), dict(clocks=(0, 32)), dict(spans=(80,)), dict(shifts=(9, 0))]:
        with pytest.raises(ValueError):
            fi.Layout(**d)
    with pytest.raises(ValueError):
        fi.setup(fixture(True), 32, 0.005, 1.501, 100, 0.3)


@needs_native
@pytest.mark.parametrize("cold", [False, True])
def test_impulses_braking_and_translation(cold):
    m = fixture(cold)
    cfg = fi.setup(m, 1, 0.0025, 1.2, 100.0, 0.3)
    tr = fi.integrate(m, cfg, (0.0, 0.0), steps=50)
    assert tr.shape == (51, 25)
    assert np.allclose(tr[0, 4:7], np.zeros(3) if cold else cfg["target_rates_rad_ps"])
    scale = m.train.duty.scale
    dt = cfg["dt_ps"]
    ia, ib, ic = m.inertia
    mass, k = cfg["mass_ev_ps2_a2"], cfg["spring_ev_a2"]
    motor = cfg["torque_pn_nm"] / EV_TO_PN_NM

    def acceleration(t):
        return np.array(
            [(t[15] + motor) / ia, (t[16] + t[22]) / ib, t[23] / ic, (t[19] - k * t[7]) / mass]
        )

    drag = np.exp(
        -dt * np.array([0.0, 0.0, cfg["drag_ev_ps"] / ic, cfg["damping_ev_ps_a2"] / mass])
    )
    for t, r in zip(tr[:-1], tr[1:], strict=True):
        first = t[[4, 5, 6, 8]] + 0.5 * dt * acceleration(t)
        last = first * drag
        target = t[[1, 2, 3, 7]] + 0.5 * dt * (first + last)
        np.testing.assert_allclose(r[[1, 2, 3, 7]], target, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(
            r[[4, 5, 6, 8]], last + 0.5 * dt * acceleration(r), atol=1e-14, rtol=1e-14
        )
        np.testing.assert_allclose(
            r[9:11] - t[9:11], 0.5 * np.array([ic, mass]) * (first**2 - last**2)[2:], atol=1e-12
        )
        d, h, e, z = m.train.mounts
        actual = replace(m.train, mounts=(d, h, e + r[7], z))
        ab, bc = actual.contact(r[1:4])
        np.testing.assert_allclose(np.r_[ab, bc], r[11:25], atol=1e-10, rtol=1e-10)
    assert scale == 1.0
    phases, reactions = fi.diagnostics(m.train, cfg, tr)
    np.testing.assert_allclose(phases[:, 1] - phases[:, 0], phases[:, 2])
    np.testing.assert_allclose(
        reactions[:, 1], EV_PER_ANGSTROM_TO_NN * np.linalg.norm(tr[:, 12:15] - tr[:, 19:22], axis=1)
    )
    cfg["requested_steps"] = 50
    info = fi.summarize(m, cfg, tr)
    assert info["energy_error_fraction"] < 0.005
    assert info["delivery_fraction"] == pytest.approx(
        info["load_work_ev"] / (info["positive_work_ev"] + max(0.0, -info["delta_energy_ev"]))
    )
    with pytest.raises(ValueError, match="continued"):
        bad = tr.copy()
        bad[4, 24] = 0.6
        fi.summarize(m, cfg, bad)


def test_each_safety_gate_is_required():
    r = dict(
        status="completed",
        ratios=[1.0, 1.0],
        throughput=1.0,
        late_throughput=1.0,
        peak_reaction_nn=8.0,
        request=dict(support=8),
        min_r_over_sigma=0.68,
        peak_phase_teeth=0.3,
        energy_error_fraction=0.005,
        delivery_fraction=0.8,
    )
    assert not fi.grade(r)
    for key, value, failed in [
        ("status", "travel", "completed"),
        ("ratios", [1.0, 0.949], "ratio"),
        ("ratios", [None, 1.0], "ratio"),
        ("throughput", 0.79, "throughput"),
        ("late_throughput", 1.101, "settled"),
        ("peak_reaction_nn", 8.001, "support"),
        ("min_r_over_sigma", 0.679, "clearance"),
        ("peak_phase_teeth", 0.301, "phase"),
        ("energy_error_fraction", 0.0051, "energy"),
        ("delivery_fraction", None, "energy"),
    ]:
        assert fi.grade(dict(r, **{key: value})) == [failed]


@needs_native
@pytest.mark.skipif(not REFERENCE.exists(), reason="Load the CAD reference for integration")
def test_shared_tooth_loaded_equilibrium():
    m = fi.assemble(
        tuple(cad(k) for k in ("S8", "S16", "S32")),
        cad("S32"),
        fi.Layout(edits=(0, 0, 0)),
        fi.Start(),
    )
    cfg = fi.setup(m, 1, 0.005, 1.0, 100.0, 0.3)
    phase = m.train.seat()
    tr = fi.integrate(m, cfg, phase, steps=42)
    r = tr[-1]
    assert abs(tr[0, 16] + tr[0, 22]) < 1e-3
    assert tr[0, 23] == pytest.approx(1620 / EV_TO_PN_NM, abs=1e-3)
    d, h, e, z = m.train.mounts
    direct = replace(m.train, mounts=(d, h, e + r[7], z)).contact(r[1:4])
    np.testing.assert_allclose(np.concatenate(direct), r[11:25], rtol=1e-9, atol=1e-9)
