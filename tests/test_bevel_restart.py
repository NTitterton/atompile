"""Short, matched continuation on the positions of all 10,092 atoms."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from nanollm.bevel import launch
from nanollm.bevel import launch_checks as ck
from nanollm.bevel import restart as r


@pytest.fixture
def code(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("restart_gear")


@pytest.fixture
def prepared(code, tmp_path):
    job = r.jobs()[0]
    cfg = code.base.settings()
    des, cmd = code.base.parts(cfg, 59)
    x = des.positions()
    request = code.base.d.Run(36, 810, False, 0.0025)
    system = launch.System(x, des, request, cmd, job.dt)
    zeros = np.zeros_like(x)
    state = system.start(x, zeros, 0.0, zeros, spinning=True)
    a = np.tile(system.row(state), (101, 1))
    a[:, 0] = 1 + np.arange(101) * job.dt
    data = dict(origin=x.copy(), x=x, v=state.v, f=state.f, reference=a)
    code.base.put(tmp_path / "starts" / (job.run + ".json"), dict(run=job.run, plan=r.PIN), data)
    return system, job, data


def synthetic(u=1.0):
    f = np.zeros((4, 10092, 3), "f4")
    f[:, 0, 0] = u * np.array([2, -2, 2, -2])
    f[:, 1, 1] = u * np.array([1, 2, 3, 4])
    return r.Field.learned(np.arange(4, dtype=float), f, np.zeros(f.shape[:2], "f4"))


def test_plan():
    jobs = r.jobs()
    assert len({j.name for j in jobs}) == 8
    assert sum(j.steps for j in jobs) == 1200
    assert len({j.run for j in jobs}) == 2


def test_mean_force_before_advancing():
    sample = synthetic()
    e, f = sample.validate("ensemble").average()
    assert e == 1.5 and f[0, 0] == 0 and f[1, 1] == 2.5
    sample.charge[0, 0] = np.pi
    with pytest.raises(ValueError, match="precision"):
        sample.validate("ensemble")
    with pytest.raises(ValueError, match="classical"):
        sample.validate("airebo")


def test_load_is_the_same_on_both_branches(prepared):
    sys, _, data = prepared
    a = r.begin(sys, data, r.Field.classical(0.0, data["f"]))
    b = r.begin(sys, data, synthetic())
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.v, b.v)
    assert a.command == b.command and a.potential != b.potential
    assert a.load == b.load == a.net == b.net == 0.0
    np.testing.assert_allclose(sys.row(a)[11], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(sys.row(b)[11], 0.0, atol=1.0e-12)
    assert r.mass_rms(sys, a.v, b.v) == 0.0
    assert r.moments(sys, a.x, synthetic()).shape == (4, 2)


@pytest.mark.parametrize("mode", ["torque", "position", "speed", "atom"])
def test_restart_rejects_changed_input(prepared, mode):
    sys, j, data = prepared
    if mode == "torque":
        data["reference"][50, 12] *= 0.5
    if mode == "position":
        data["x"][sys.ends[0].ids[0], 2] += 0.01
    if mode == "speed":
        data["v"][sys.ends[1].ids[1], 0] += 0.1
    if mode == "atom":
        data["v"][sys.ends[0].rim[0], 1] += 1.0e2
    with pytest.raises(ValueError):
        r.begin(sys, data, r.Field.classical(0.0, data["f"]))


def test_resume_and_replay_both_kicks(code, tmp_path, prepared):
    sys, job, data = prepared
    calls = []

    def engine(xyz):
        calls.append(1)
        return r.Field.classical(0.0, data["f"])

    def read(n):
        return [entry[3] for entry in code.walk(tmp_path, job, engine=engine, receipt={}, limit=n)]

    first = np.array(read(2))
    second = np.array(read(2))
    assert len(calls) == len(second) == 4
    np.testing.assert_array_equal(first, second[: len(first)])
    ck.check_trace(sys, second, False)
    assert r.compare_original(job, second, data)["drive_rad"] > 0
    path = tmp_path / job.name / "003.npz"
    with path.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="Changed block"):
        read(1)


def test_ensemble_replay_has_no_engine_side_effect(code, tmp_path, prepared):
    job = r.jobs()[4]
    receipt = {"trial": True}

    def measure(x):
        return synthetic(0.01)

    def forbidden(x):
        raise AssertionError("Evaluated a stored prediction")

    rows = [
        entry[3] for entry in code.walk(tmp_path, job, engine=measure, receipt=receipt, limit=2)
    ]
    replay = [
        entry[3] for entry in code.walk(tmp_path, job, engine=forbidden, receipt=receipt, limit=0)
    ]
    np.testing.assert_equal(replay, rows)
