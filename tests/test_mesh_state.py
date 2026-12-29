"""Independent contact sum, shaft moment and connectivity checks."""

import math
from copy import deepcopy

import numpy as np
import pytest

from atompile import mesh_state as a
from nanollm.workshop import loaded_mesh as m
from nanollm.workshop import small_rim as d
from nanollm.workshop import tooth_scan as scan


@pytest.fixture(scope="module")
def control():
    machine = d.fleet()[0]["963.reference"]["fixed"].machine
    # The calibration angle is outside the new comparison.
    turn = 0.125
    seat = scan.t.Point(*scan.portion(machine, np.array([turn]), True)[0][0])
    frame = m.Fixture.build(machine, scan.t.coordinates(machine, turn, seat.lag))
    return seat, frame


def test_s8_graph(control):
    _, frame = control
    a = frame.driver
    assert a.hub.sum() == 997 and frame.follower.hub.sum() == 1587
    metric = m.driver_metric(a)
    assert len(metric.order) == 3 * (4518 - 997)
    edited = deepcopy(a)
    edited.bonds[0] = edited.bonds[1]
    with pytest.raises(ValueError, match="driver"):
        m.driver_metric(edited)


def test_pinned_contact(control):
    seat, frame = control
    x = frame.positions(frame.zeros())
    z = np.r_[frame.driver.z, frame.follower.z]
    result = a.interface(z, x, frame.n, frame.axis)
    assert result["output_pN_nm"] == pytest.approx(925 - seat.imbalance_pN_nm, abs=1e-7)
    assert result["input_pN_nm"] == pytest.approx(seat.input_pN_nm, abs=1e-7)
    assert result["gap"] == pytest.approx(seat.gap, abs=1e-12)
    assert result["support_nN"] == pytest.approx(seat.support_nN, abs=1e-12)
    assert result["reactive"] == 0
    for tag, slice_, center in (
        ("input", slice(0, frame.n), 0.0),
        ("output", slice(frame.n, None), frame.axis),
    ):
        energies = []
        for theta in (-1e-6, 1e-6):
            moved = x.copy()
            moved[slice_] = m.parts.rotate(x[slice_] - center, theta) + center
            energies.append(a.interface(z, moved, frame.n, frame.axis)["energy_eV"])
        fd = (energies[1] - energies[0]) * a.EV_TO_PN_NM / 2e-6
        assert fd == pytest.approx(result[tag + "_pN_nm"], rel=2e-7)


def test_support_reconstruction(control):
    _, frame = control
    state = frame.zeros()
    state[-1] = 0.01
    xyz = frame.positions(state)
    f = np.zeros_like(xyz)
    f[frame.n + np.flatnonzero(frame.follower.hub)[0], 0] = 1.0
    values = a.evaluate(frame, xyz, f)
    assert values["net_eV_A"] == 1
    assert values["mobile_eV_A"] == 0
    assert values["follower"]["angle_rad"] == pytest.approx(0.01, abs=1e-13)
    assert values["follower"]["deformation_A"] < 1e-12
    assert values["follower"]["remaining_pN_nm"] == 0
    first = np.flatnonzero(frame.driver.hub)[0]
    xyz[first, 1] += 0.0002
    with pytest.raises(ValueError, match="hub"):
        a.evaluate(frame, xyz, f)


def test_graph():
    z = np.array([6, 1, 1])
    e = np.array([[0, 1], [0, 2]])
    x = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-1.1, 0.0, 0.0]])
    assert a.graph(z, x, e)["lost"] == 0
    x[2, 0] = 1.11
    assert a.graph(z, x, e)["inner"] == 1
    x[2, 0] = 2.0
    assert a.graph(z, x, e)["lost"] == 1
    with pytest.raises(ValueError):
        a.graph(z, x, e[[0, 0]])


def test_disjoint():
    z = np.array([6, 1])
    x = np.array([[10.0, 0.0, 0.0], [10.01, 0.0, 0.0]])
    for delta in (0.02, math.pi * 4):
        x[1, 0] = 10 + delta
        with pytest.raises(ValueError):
            a.interface(z, x, 1, np.zeros(3))
