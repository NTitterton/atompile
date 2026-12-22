"""Catch ledger, sensing, atom order and replay errors independently of the solver."""

import importlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from nanollm.bevel import dynamics as d
from nanollm.bevel import launch, motor
from nanollm.bevel import launch_checks as checks
from nanollm.bevel import launch_metrics as metrics


def run():
    des = d.Design(d.Mount(1.625, 1.125, 0), input_tube=1 / 16)
    trial = d.Run(36, -810)
    cmd = motor.Motor(1.25, 5, 2, 1, 0.005)
    q = launch.System(des.positions(), des, trial, cmd, 0.0002)

    def force(x):
        delta = x - q.origin
        return 3 * float((delta**2).sum()), -6 * delta

    s = q.start(q.origin, np.zeros_like(q.origin), *force(q.origin), spinning=True)
    frames = [q.row(s)]
    for _ in range(50):
        q.advance(s, force)
        frames.append(q.row(s))
    return q, s, np.array(frames)


def test_readings_and_trajectory():
    q, s, y = run()
    checks.check_trace(q, y, False)
    assert checks.hash_arrays(s.x, s.v, s.f, y) == checks.check_state(q, s, y)["checksum"]
    for col in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
        bad = y.copy()
        bad[len(y) // 2, col] += 0.01
        with pytest.raises(ValueError):
            checks.check_trace(q, bad, False)
    bad = y.copy()
    bad[-1, -2] += 0.1
    with pytest.raises(ValueError, match="saved measurements"):
        checks.check_state(q, s, bad)
    s.x[q.ends[1].ids[0], 1] += 0.001
    with pytest.raises(ValueError, match="end position"):
        checks.check_state(q, s, y)


def test_measurement_times_and_alternative_command():
    q, _, a = run()
    y = np.repeat(a, 10, axis=0)
    y = np.vstack([y[:500], a[-1]])
    y[:, 0] = np.arange(len(y)) * q.dt
    y[:, 3] = q.trial.omega
    y[:, 19] = 0.9 * q.trial.omega
    y[:, 12] = q.trial.load / d.TORQUE * q.drive.bias
    y[-1, 19] = 100 * q.trial.omega
    summary, rows = metrics.flexible(q, y)
    assert len(rows) == 20
    assert rows[-1]["time_ps"] == pytest.approx(0.095)
    assert summary["speed_gap"] == pytest.approx(0.1)
    assert summary["command_gap"] == pytest.approx(0.5)
    assert summary["mesh_mean_peak_nn"] <= summary["mesh_peak_nn"]


def test_audit_heat_blocks(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    audit = importlib.import_module("launch_audit")
    b = audit.experiment
    cfg = b.settings()
    cfg["duty"].update(duration_ps=0.002, checkpoint_ps=0.001)
    cfg["heating"].update(duration_ps=0.002)
    tag = b.fingerprint(b.spec(cfg))
    job = b.schedule(cfg)[0]
    des, drive = b.parts(cfg, 40)
    sys = launch.System(des.positions(), des, d.Run(36, 810), drive, 0.0002)
    start = sys.start(
        sys.origin, np.zeros_like(sys.origin), 0.0, np.zeros_like(sys.origin), spinning=False
    )
    monkeypatch.setattr(b, "start", lambda *args, **kwargs: (sys, start, "seed", {}))

    def zero(x):
        return 0.0, np.zeros_like(x)

    monkeypatch.setattr(
        b,
        "integrate",
        lambda cfg, system, j, s, k: (b.step(system, s, zero, cfg, j, k), [0.0, 0.0]),
    )
    b.operate(cfg, tmp_path, "heat", name=job.name)
    blocks = list(audit.directory_blocks(tmp_path, job))
    out = audit.trajectory(cfg, job, sys, start, "seed", {}, tag, blocks, None)
    assert out["job"] == asdict(job) and out["steps"] == 10
    assert out["summary"]["bath_ev"] > 0
    assert out["summary"]["absolute_residual_ev"] < 1e-9
    blocks[1][0]["previous"] = "different"
    with pytest.raises(ValueError, match="Discontinuous"):
        audit.trajectory(cfg, job, sys, start, "seed", {}, tag, blocks, None)


def test_five_program_summary_keeps_both_signs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    result = importlib.import_module("launch_results")
    b = result.audit.experiment
    cfg = b.settings()
    rigid = []
    runs = {}

    def fake(i, load):
        row = dict.fromkeys(result.COMMON, 0.0)
        row.update(reading_count=18, speed_gap=i / 100, output_progress=1.0 + np.sign(load) / 10)
        return row

    for p in cfg["programs"]:
        for load in cfg["duty"]["load_pn_nm"]:
            rigid.append(dict(program=p["id"], load=load, summary=fake(0, load)))
    frame = dict(
        lost=0,
        inter_piece=0,
        inner_extra=0,
        extra_other=0,
        extra_hh=0,
        mesh_ratio=0.8,
        min_ratio=0.72,
        opposite_gap=17.0,
        max_pair_error_nn=1e-10,
        exclusions=[],
        again=[0.0, 0.0],
    )
    for job in b.schedule(cfg):
        runs[job.name] = dict(
            job=asdict(job),
            frames=[frame] * (job.blocks + 1),
            steps=job.blocks * job.count,
            summary=fake(job.program, job.load),
            max_imbalance_nn=1e-8,
        )
    source = dict(rigid=rigid, runs=runs, tag="test", plan={"protocol": b.PIN})
    out, table = result.summarize(cfg, source)
    assert len(table.splitlines()) == 51
    assert len(out["by_sign"]) == 50 and out["checks"]["frames"] == 1510
    assert out["mean"]["refined"]["59"]["output_progress"] == 1.0
    assert out["difference"]["coarse"]["59-40"]["speed_gap"] == pytest.approx(0.19)
    assert out["max_refinement_change"]["speed_gap"] == 0
    rigid.pop()
    with pytest.raises(ValueError, match="Incomplete control"):
        result.summarize(cfg, source)
