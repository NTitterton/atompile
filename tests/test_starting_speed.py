"""Confirm only the two shaft speeds change within each seating condition."""

from __future__ import annotations

import importlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from test_torque import pair

from nanollm.gears import duty, dynamics
from nanollm.gears.parts import LIBRARY
from nanollm.gears.tandem import Mount
from nanollm.transmission import governor as gv


@pytest.fixture
def launch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("starting_speed")


def test_factorial_layout(launch):
    cfg = launch.settings()
    jobs = launch.tasks(cfg)
    assert len(jobs) == len({launch.fingerprint(launch.contract(t)) for t in jobs}) == 72
    frames = Counter()
    for seat, ((k, z, g), i, t) in jobs:
        frames[i, t.dx, t.dz, t.scale, t.start] += 1
        assert t.request().loads[0] in (-1620, 1620)
        assert (k, z, g, t.wheel, t.pitches) == (100, 0.3, 1.4, "S32", 32)
        assert seat in ("loaded", "free")
    assert len(frames) == 9 and set(frames.values()) == {8}


@pytest.mark.skipif(not (gv.LIBRARY.is_file() and LIBRARY.is_file()), reason="Need drive kernels")
@pytest.mark.parametrize("cold", [True, False])
@pytest.mark.parametrize("sign", [-1, 1])
def test_identical_seating_matches_reference(monkeypatch, launch, cold, sign):
    """Force both velocity conditions to the identical, independently specified angle."""
    monkeypatch.setattr(dynamics, "initialize", lambda *_: 0.01)
    mesh = pair()
    args = (
        mesh,
        Mount(7.65, 0.2, 0),
        duty.Duty((260.0 * sign,), 32, dt_ps=0.01),
        gv.Governor(1, 25, 0),
    )
    kw = dict(stiffness=30.0, zeta=0.7, pitches=1, record=True, gain=1.4)
    first, x = gv.run(*args, cold=cold, **kw)
    want, y = gv.run(*args, cold=not cold, **kw)
    got, t = launch.switch_speed(mesh, first)
    np.testing.assert_array_equal(t, y)
    assert got == want
    assert first["cold"] == cold
    np.testing.assert_array_equal(x[0, [0, 1, 2, 6, 11]], t[0, [0, 1, 2, 6, 11]])
    assert (x[0, 3:5] != t[0, 3:5]).all()
    launch.energy.verify_work(first)
    launch.energy.verify_work(got)
    with pytest.raises(ValueError):
        launch.switch_speed(mesh, dict(first, profile_sha256="not a feedback run"))


def test_unseated_is_paired(launch):
    m = dict(status="unseated", cold=False, steps=0, failures=["unseated"], profile_sha256=None)
    observed, x = launch.switch_speed(None, m)
    assert x is None and observed == dict(m, cold=True)


def test_charge_for_initial_speed(launch):
    rep = importlib.import_module("starting_results")
    # At t=0 the driver and follower have 2 and 1 eV. Each retains 0.5 eV at the end.
    m = dict(
        status="completed",
        cold=False,
        target_driver_rad_ps=0.5,
        ratio=0.5,
        driver_inertia_ev_ps2=16.0,
        follower_inertia_ev_ps2=32.0,
        positive_work_ev=8.0,
        delta_driver_ev=-1.5,
        delta_follower_ev=-0.5,
        delta_energy_ev=-3.0,
    )
    assert rep.cost(m) == (3.0, 12.0)
    assert rep.cost(dict(m, delta_energy_ev=-1.0)) == (3.0, 11.0)
    assert rep.cost(dict(status="unseated")) == (None, None)
    with pytest.raises(ValueError):
        rep.cost(dict(m, delta_driver_ev=-5.5, delta_energy_ev=-7.0))


def test_compare_one_initial_condition_at_a_time(launch):
    rep = importlib.import_module("starting_results")
    left = [
        dict(index=i, admissible=i != 1, delivery=v, including_spin=v * 0.8)
        for i, v in enumerate((0.5, 0.0, 0.7))
    ]
    right = [
        dict(index=i, admissible=i > 0, delivery=v, including_spin=v)
        for i, v in enumerate((0.0, 0.3, 0.6))
    ]
    r = rep.pair(left, right)
    assert r["gained"] == r["lost"] == 1 and r["n"] == 3
    assert r["difference"] == pytest.approx(0.1)
    assert r["including_spin"] == pytest.approx(0.02)
    with pytest.raises(ValueError):
        rep.pair(left, right[::-1])
