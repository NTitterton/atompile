"""A screening field must have the correct signs on both derivatives and under exchange."""

from dataclasses import replace

import numpy as np
import pytest

from nanollm.gears import backdrive as b
from nanollm.gears import response as f
from nanollm.gears import reversing
from nanollm.gears import surrogate as s

native = pytest.mark.skipif(not s.LIBRARY.exists(), reason="Build the interpolation kernel")


def test_grid_covers_each_field_once():
    keys = list(f.entries())
    assert len(keys) == 192
    assert set(f.field_index(*key) for key in keys) == set(range(192))
    assert f.SHAPE == (512, 129, 8)
    with pytest.raises(ValueError):
        s.setup(f.BASE, b.Trial("S16", -450, 50, cold=True))
    with pytest.raises(ValueError):
        s.setup(replace(f.BASE, trim=0.07), b.Trial("S8", 900, 50))


def well(stiffness):
    y = np.linspace(-0.5, 0.5, 129)
    result = np.zeros(f.SHAPE)
    result[:, :, 0] = 0.5 * stiffness * y**2
    result[:, :, 2] = stiffness * y / 128
    result[:, :, 7] = 0.9
    return result


@native
@pytest.mark.parametrize("input_name", ["S8", "S16"])
def test_known_equilibrium_and_work(input_name, monkeypatch):
    table = s.Fields(np.array([well(30), well(38)]))
    monkeypatch.setattr(f, "field_index", lambda _, span, axial: int(axial == -3))
    monkeypatch.setattr(s, "inertia", lambda _: 100.0)
    t = b.Trial(input_name, -450, 60, start=5.125)
    p = replace(f.BASE, upper_axial=-3)
    j, k, setup = s.setup(p, t)
    assert (j, k) == (0, 1)
    pa, pb = setup[:2]
    target = t.load / s.EV_TO_PN_NM * pb / 68
    v = table.screen(p, t, substeps=512)
    assert v["status"] == "completed"
    assert v["initial_phase_teeth"] == pytest.approx(target, abs=1e-7)
    # For this deliberately light rotor finite-step viscous damping
    # reduces steady work by tanh(x)/x. The equilibrium has a short transient.
    x = t.pitch**2 * abs(t.load) / (s.EV_TO_PN_NM * pb * 100 * 2 * 512)
    assert v["load_work_ev"] / t.reference_work == pytest.approx(np.tanh(x) / x, abs=5e-5)
    fine = table.screen(p, t, substeps=2048)
    assert abs(fine["load_work_ev"] - t.reference_work) < 0.08 * abs(
        v["load_work_ev"] - t.reference_work
    )
    monkeypatch.setattr(s, "inertia", lambda _: 17602.0)
    assert table.screen(p, t)["load_work_ev"] == pytest.approx(t.reference_work, rel=1e-4)
    assert v["delivery_fraction"] == pytest.approx(1, abs=1e-4)
    assert v["energy_error_fraction"] < 1e-5
    qe = [[14.11, -0.103], [-17.12, 0.122]]
    pts = table.contacts(replace(p, trim=0.05), t, qe)
    for q, (_, y) in zip(pts, qe, strict=True):
        assert q[0] == pytest.approx(15 * y * y + 19 * (y + 0.05) ** 2)
        assert q[4] * pa == pytest.approx(q[5] * pb, abs=1e-10)
        assert q[5] * pb == pytest.approx(-30 * y - 38 * (y + 0.05))
    with pytest.raises(ValueError, match="Unsupported"):
        table.contacts(p, t, [[0, 0.44]])


@native
def test_driver_gradient_wraps_without_seam():
    a = well(4)
    u = np.arange(512.0) / 512 * 2 * np.pi
    a[:, :, 0] += np.sin(u)[:, None]
    a[:, :, 1] = np.cos(u)[:, None] * (2 * np.pi / 512)
    table = s.Fields(a[None])
    p = replace(f.BASE, span=81.25, axial=-7, stagger=0.34)
    t = b.Trial("S16", 450, 60)
    x = np.array([[0, 0], [15.999, -0.13], [-16.001, -0.13], [8.453, 0.013]])
    h = 1e-6
    u, v = table.contacts(p, t, x)[:, 4:6].T
    pa, pb = s.setup(p, t)[-1][:2]
    for axis, expected in enumerate((-u * pa + v * pb, -v * pb)):
        w = np.eye(2)[axis] * h
        numeric = (table.contacts(p, t, x + w)[:, 0] - table.contacts(p, t, x - w)[:, 0]) / (2 * h)
        np.testing.assert_allclose(expected, numeric, atol=1e-8)
    assert u[1] == pytest.approx(u[2])
    with pytest.raises(ValueError, match="Unsupported"):
        table.contacts(replace(p, axial=7), t, x)


@pytest.mark.skipif(
    not f.parts.REFERENCE.exists() or not f.parts.LIBRARY.exists() or not s.LIBRARY.exists(),
    reason="Build kernels and load CAD",
)
@pytest.mark.parametrize("motor", ["S16", "S8"])
def test_single_track_superposition_recovers_unequal_heights_and_phase(motor, monkeypatch):
    p = replace(f.BASE, upper_axial=3, stagger=0.53125, trim=0.03125)
    t = b.Trial(motor, 450, 65, start=5.125)
    pair, mount = reversing.placement(p, t, False)
    full = b.bodies(p)
    if motor == "S16":
        full = b.exchange(full)
    monkeypatch.setattr(f, "field_index", lambda _, span, axial: int(axial == 3))
    x = np.random.default_rng(12).integers([-512, -20], [512, 20], size=(128, 2)) / [32, 128]
    i = (x[:, 0] * 32).astype(int) % 512
    j = (x[:, 1] * 128).astype(int) + 64
    grid = []
    for upper, dz in enumerate((-5, 3)):
        _, _, start, offset, trim, _ = s.setup(p, t)[-1]
        nodes = np.zeros(f.SHAPE)
        q = (i + int((start + upper * offset) * 32)) % 512
        e = j + int(upper * trim * 128)
        poses = full.poses(q / 32, e / 128 - 0.5, 82, dz if motor == "S8" else -dz)
        raw = full.contacts(poses)
        nodes[q, e] = raw
        grid.append(f.node_values(full, nodes))
    expected = pair.contacts(pair.poses(*x.T, mount.span, mount.axial))[:, [0, 1, 2, 3, 4, 5, 7]]
    np.testing.assert_allclose(
        s.Fields(np.array(grid)).contacts(p, t, x), expected, atol=1e-9, rtol=1e-8
    )
