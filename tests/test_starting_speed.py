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
