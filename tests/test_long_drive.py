import copy
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import dynamics, large, parts
from nanollm.gears import long_drive as ld

P = large.read(ld.PLAN)
NEEDS = pytest.mark.skipif(
    not (Path(dynamics.__file__).with_name("_trajectory.so").is_file() and parts.LIBRARY.is_file()),
    reason="Compile native kernels",
)


def test_new_positions_and_continuous_boundaries():
    cases = ld.settings(P)
    assert len(cases) == 64 and ld.digest(ld.PLAN) == ld.PLAN_SHA
    old = large.settings(large.read(Path("configs/large.json")))
    assert not {r["start"] for r in old} & {r["start"] for r in cases}
    for load in P["loads"]:
        assert [x["start"] for x in cases if x["load"] == load] == list(range(0, 32, 2))
    assert len(list(ld.tasks(dict(setups=cases, programs=P["arms"])))) == 384
    assert ld.grid(P, "warm") == (0.02, [240000, 480000, 720000], 750)
    assert ld.grid(P, "half") == (0.01, [480000, 960000, 1440000], 1500)
    assert ld.grid(P, "cold") == (0.02, [243750, 483750, 723750], 750)


@NEEDS
@pytest.mark.skipif(not parts.REFERENCE.is_file(), reason="Load Moore CAD")
@pytest.mark.parametrize("mode", ld.MODES)
@pytest.mark.parametrize("load", [360, -360])
def test_identical_continuous_trace_and_separate_cycle_energy(mode, load):
    mesh = parts.Mesh.parse("P6-P6")
    mount = large.Mount(30.9, 5, 0)
    plan = dict(P, pitch_ps=40, pitches_per_cycle=6)
    dt, ends, _ = ld.grid(plan, mode)
    trace = ld.integrate(mesh, mount, dict(load=load, scale=1.0), 40, mode == "cold", dt, ends[-1])
    ref = dynamics.drive(
        mesh,
        mount.span,
        mount.axial,
        mount.clock,
        load,
        pitch_ps=40,
        dt=dt,
        pitches=18,
        cold=mode == "cold",
        fast=True,
    )
    np.testing.assert_array_equal(ref.trace, trace[:, :10])
    result = ld.observe(trace, mesh, plan, mode)
    ld.check(result, plan, mode)
    assert result["whole"]["load_work_ev"] == ref.metrics["load_work_ev"]
    broken = copy.deepcopy(result)
    broken["cycles"][0]["net_work_ev"] += 1
    with pytest.raises(ValueError, match="cycles"):
        ld.check(broken, plan, mode)
    broken = copy.deepcopy(result)
    broken["samples"][-1][-1] += 1
    with pytest.raises(ValueError, match="peak"):
        ld.check(broken, plan, mode)


def test_failure_on_later_cycle_keeps_the_first_one():
    plan = dict(P, pitch_ps=1, pitches_per_cycle=1)
    trace = np.zeros((64, 11))
    trace[:, 0] = np.arange(64) * 0.02
    trace[:, 1] = trace[:, 0]
    trace[:, 2] = -trace[:, 0]
    trace[:, 6] = 1.0
    trace[:, 8] = 1.0
    trace[:, 9] = 1.0
    trace[:, 10] = trace[:, 0]
    trace[-1, 4] = 0.5

    class Gear:
        inertia = 1.0

    class Pair:
        ratio = 1.0
        follower = Gear()

    out = ld.observe(trace, Pair(), plan, "warm")
    assert out["cycles"][0]["admissible"] and out["cycles"][1]["status"] == "slipped"
    assert not out["passed"] and out["credit"] == 0
    ld.check(out, plan, "warm")
