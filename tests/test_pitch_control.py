"""Signed loads, angle averaging and exact power accounting on a noiseless drive."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.bevel import dynamics as d
from nanollm.bevel import launch, motor, pitch


def motion(sign, method):
    # Analytical motion. Constant supplied angle increments are maintained by
    # an opposing contact moment. The output follows viscous decay.
    q = d.Run(36, sign * 810, False, 0.0025)
    cmd = motor.Motor(1.25, 10, 2, 1, 0.5)
    s = SimpleNamespace(stride=2, dt=0.25, trial=q, drive=cmd, inertia=np.array([180.0, 100.0]))
    n = 145
    r = {k: np.zeros(n) for k in launch.COLUMNS}
    r["time_ps"] = s.dt * np.arange(n)
    r["drive_rad_ps"][:] = q.omega
    r["drive_rad"] = r["time_ps"] * q.omega
    r["drive_rim_rad"] = r["drive_rad"]
    r["drive_rim_rad_ps"] = r["drive_rad_ps"]
    r["command_ev"][:] = cmd.command(q, 0, q.omega)
    r["drive_torque_ev"] = -r["command_ev"]
    r["input_ev"] = r["drive_rad"] * r["command_ev"]
    r["positive_ev"] = r["input_ev"]
    damping = abs(q.load / q.omega) / d.TORQUE
    velocity = q.omega * np.exp(-r["time_ps"] * damping / s.inertia[1])
    r["output_rad_ps"] = velocity
    r["output_rad"][1:] = np.cumsum(0.5 * s.dt * (velocity[1:] + velocity[:-1]))
    r["output_rim_rad"] = r["output_rad"]
    r["load_ev"] = 0.5 * s.inertia[1] * (velocity[0] ** 2 - velocity**2)
    r["kinetic_ev"] = 0.5 * s.inertia[1] * velocity**2
    r["potential_ev"] = r["input_ev"]
    return s, r, np.column_stack([r[k] for k in launch.COLUMNS])


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("method", ["average", "instant"])
def test_signed_balance(sign, method):
    s, r, z = motion(sign, method)
    stats = pitch.analyze(s, z, method)
    assert stats["full"]["readings"] == 72
    assert stats["opening"]["readings"] == 18
    assert stats["full"]["mae"]["drive"] < 1.0e-11
    assert stats["full"]["mae"]["output"] > 0.9
    assert stats["max_balance_error_ev"] == 0
    assert stats["full"]["load_ev"] == pytest.approx(r["load_ev"][-1])
    alt = z.copy()
    alt[8, launch.COLUMNS.index("command_ev")] += 0.1
    with pytest.raises(ValueError, match="feedback"):
        pitch.analyze(s, alt, method)
    alt = z.copy()
    alt[8, launch.COLUMNS.index("load_ev")] += 0.01
    with pytest.raises(ValueError, match="dissipated"):
        pitch.analyze(s, alt, method)
    with pytest.raises(ValueError, match="complete motor"):
        pitch.analyze(s, z[:-1], method)


def test_causality(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_pitch as experiment

    s, r, z = motion(1, "average")
    r["drive_rad_ps"][2] = s.trial.omega * 2
    pitch.controls(s, r, "average")
    with pytest.raises(ValueError, match="feedback"):
        pitch.controls(s, r, "instant")
    # Only the preceding interval of the shaft angle enters the new decision.
    state = SimpleNamespace(step=2, angle=[r["drive_rad"][2]])
    assert experiment.decision(s, state, 0.0) == r["command_ev"][2]
    assert experiment.decision(s, state, -0.1) == 0.0
    state.step = 3
    with pytest.raises(ValueError, match="interval"):
        experiment.decision(s, state, 0.0)
    state.step = 0
    with pytest.raises(ValueError):
        experiment.decision(s, state, 0.0)


def test_schedule(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_pitch as experiment

    _, parent, ctx, branches = experiment.conditions()
    assert parent == ctx["source"] and len(branches) == 8
    assert sum((j.blocks - j.start) * j.source.count for j in branches) == 1_890_000
    common = {}
    for j in branches:
        assert j.start == int(j.method == "instant") * 36
        s, _, trace = motion(1 if j.source.load > 0 else -1, j.method)
        common[j.name] = pitch.analyze(s, trace, j.method)
    assert pitch.compare(common)["refined"]["output_mae"] == 0.0
    common.pop(j.name)
    with pytest.raises(ValueError):
        pitch.compare(common)


def test_summary_and_first_window(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_pitch as experiment
    import pitch_results as study

    _, _, plan, jobs = experiment.conditions()
    observation = {
        "exclusions": [],
        "lost": 0,
        "inter_piece": 0,
        "inner_extra": 0,
        "min_ratio": 0.9,
        "max_pair_error_nn": 0.0,
    }
    rows = {}
    for j in jobs:
        s, _, z = motion(1 if j.source.load > 0 else -1, j.method)
        rows[j.name] = {"frames": [observation] * 145, "metrics": pitch.analyze(s, z, j.method)}
    raw = {"plan": plan, "origin": "unit test", "records": rows}
    report = study.summarize(raw)
    assert report["extra_steps"] == 1_890_000
    assert report["frames"] == 1160
    assert report["comparison"]["refined"]["output_mae"] == 0.0
    rows[j.name]["metrics"]["intervals"][14]["output"] += 0.5
    with pytest.raises(ValueError, match="summary"):
        study.summarize(raw)


def test_overlap(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_pitch as e

    branch = next(j for j in e.conditions()[-1] if j.method == "average")
    first = {name: np.zeros(2) for name in ("x", "v", "f", "angle", "rate")}
    state = SimpleNamespace(**first, step=2 * branch.source.count)
    first["trace"] = np.ones((5, 21))
    monkeypatch.setattr(e.base, "get", lambda *a: ({"state": {"step": state.step}}, "key", first))
    new = first["trace"].copy()
    new[-1, 12] = 0
    e.overlap(tmp_path, branch, 2, state, new)
    new[-2, 12] = 0
    with pytest.raises(ValueError, match="Different motion"):
        e.overlap(tmp_path, branch, 2, state, new)
