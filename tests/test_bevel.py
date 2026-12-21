"""Fixed-axis geometry, dynamics, shared support motions and independent forces."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from nanollm.bevel import contact, dynamics, geometry, service, shafts

GATES = json.loads(Path("configs/bevel.json").read_bytes())["gates"]


def test_drawing_and_axes():
    body = geometry.assembly()
    stats = body.summary()
    assert (stats["atoms"], stats["bonds"]) == (10092, 14810)
    assert stats["angle_degrees"] == pytest.approx(90.042434, abs=0.000001)
    assert stats["lateral_angstrom"] == pytest.approx(-0.91219, abs=0.00001)
    x = dynamics.Design().positions()
    np.testing.assert_allclose(x, body.xyz, atol=3e-12, rtol=0.0)
    assert min(stats["minimum_separation"].values()) > 12.0
    with pytest.raises(ValueError, match="opposite"):
        body.meshing(geometry.Mount(-4.0, -4.0))
    for item in [np.nan, True, "1", 4.01]:
        with pytest.raises(ValueError):
            geometry.Mount(item)


def test_all_poses_preserve_bonds_and_the_omitted_pairs_are_distant():
    body = geometry.assembly()
    mount = geometry.Mount(0.1, 0.2, 0.3)
    d = dynamics.Design(mount, 0.1, 0.2, -0.12)
    i, j = body.bonds.T
    lengths = np.linalg.norm(body.xyz[i] - body.xyz[j], axis=1)
    for alpha in [-4.2, 0.0, 1.2, 3.65]:
        x = d.positions(alpha)
        np.testing.assert_allclose(
            np.linalg.norm(x[i] - x[j], axis=1), lengths, atol=8e-12, rtol=0.0
        )
        for m, n in [(0, 1), (1, 3), (0, 2)]:
            closest = cKDTree(x[body.chunks == m]).query(x[body.chunks == n])[0].min()
            assert closest > geometry.LIMIT and closest >= min(body.separation(mount).values())


def test_force_signs_reference_and_rebuilt_neighbors():
    body = geometry.assembly()
    m = geometry.Mount(1.5, 1.25, 0.25)
    t = np.arange(96) * np.pi / 4000
    poses = np.column_stack([t, t - 0.01])
    trimmed = contact.scan(*body.meshing(m), poses)
    full = contact.scan(*body.meshing(m, trim=False), poses)
    np.testing.assert_allclose(trimmed, full, rtol=1e-11, atol=1e-11)
    for i in (0, 17, 53, 95):
        np.testing.assert_allclose(
            trimmed[i], contact.oracle(body, m, *poses[i]), rtol=1e-8, atol=1e-9
        )
    h = 1.0e-6
    sample = [(0.0, 0.0), (-h, 0.0), (h, 0.0), (0.0, -h), (0.0, h)]
    e = contact.scan(*body.meshing(m), sample)
    np.testing.assert_allclose(-(e[2::2, 0] - e[1::2, 0]) / (2 * h), e[0, 4:6], atol=3e-6)


def test_support_wrap_and_signed_gradient(tmp_path):
    pair = shafts.load()
    assert 0.706 < pair.bound() < 0.707
    theta = np.array([0.0, -0.000001, 0.00004, np.pi / 8 + 0.0007])
    for table in (pair.drive, pair.output):
        value = dynamics.sampling(table, theta)
        np.testing.assert_allclose(value, dynamics.sampling(table, theta - 2 * np.pi), atol=1e-9)
        h = 5e-8
        derivative = (dynamics.sampling(table, theta + h) - dynamics.sampling(table, theta - h)) / (
            2 * h
        )
        np.testing.assert_allclose(-derivative[:, 0], value[:, 5], atol=2e-6, rtol=0)
        with pytest.raises(ValueError):
            dynamics.sampling(table[:1], theta)
    file = tmp_path / "bad"
    file.write_bytes(shafts.TABLE.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Different"):
        shafts.load(file)


def test_invalid_trials():
    for kw in (
        dict(pitch_ps=np.inf),
        dict(load=0),
        dict(pitches=True),
        dict(cold=1),
        dict(pitch_ps=120, pitches=32, dt=0.0005),
    ):
        with pytest.raises(ValueError):
            dynamics.Run(**kw)
    with pytest.raises(ValueError):
        dynamics.Design(phase=0.36)
    for angles in (np.array([[0.0, np.nan]]), np.array([[0.5]]), np.zeros((0, 2))):
        with pytest.raises(ValueError):
            contact.scan(*geometry.assembly().meshing(geometry.Mount()), angles)


@pytest.mark.parametrize(("cold", "load"), [(True, -810), (False, 360)])
def test_rotating_the_drive_tube_keeps_the_follower(cold, load):
    pair = shafts.load()
    d = dynamics.Design(geometry.Mount(1.375, 1.375), phase=0.002, output_tube=-1 / 24)
    trial = dynamics.Run(18.0, load, cold, dt=0.02, pitches=1)
    base = dynamics.solve(d, trial, pair)
    actual = dynamics.solve(replace(d, input_tube=3 / 32), trial, pair)
    mapped = service.register(base, 3 / 32, pair)
    assert len(actual.trace) > 10 and mapped.design == actual.design
    np.testing.assert_array_equal(actual.trace[:, :5], base.trace[:, :5])
    np.testing.assert_allclose(actual.trace, mapped.trace, atol=3e-12, rtol=0)
    result = dynamics.summarize(mapped)
    assert result["relative_error"] < 0.005 and result["load_ev"] > 0
    assert result["peak_nn"]["guide_a"] != dynamics.summarize(base)["peak_nn"]["guide_a"]
    assert service.register(base, 0.0, pair) is base


def test_service_penalties():
    row = dict(
        status="completed",
        peak_nn=dict(mesh=8, guide_a=16, guide_b=2, shaft_a=14, shaft_b=5),
        relative_error=0.004,
        delivery=0.86,
        r_over_sigma=0.7,
        bearing_ratio_bound=0.71,
        ratio=1.0,
        phase_teeth=0.29,
    )
    good = service.grade(row, GATES)
    bad = service.grade(
        dict(row, status="slipped", peak_nn=dict(row["peak_nn"], mesh=8.01), r_over_sigma=0.66),
        GATES,
    )
    assert good["credit"] == 0.86 and not good["violations"]
    assert bad["credit"] == 0 and bad["violations"] == ["slipped", "clearance", "mesh"]
    assert service.utility(0.6, 0.4) == pytest.approx(0.425)
    assert service.utility(0.6, 0.4) == service.utility(0.4, 0.6)
