"""Check panel identity, atomic publication and cold-start release conditions."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.workshop import start_angle as run

r, solver = run.api, run.solver


def test_jobs():
    one, two = map(run.jobs, run.PHASES)
    assert one == two[::-1] and len(set(one)) == 256
    assert len(one) * len(r.METHODS) == 1280
    for i in (0, 7, 8, 15):
        subset = {key for key in one if key[1] == i}
        assert len(subset) == 16
    with pytest.raises(ValueError):
        run.jobs("continue")
    with pytest.raises(ValueError):
        run.path(Path("."), "measure", (r.TRANSFER, 16, r.motion.PANELS[0], r.COLD[0]))


def test_group_label_and_repeat(tmp_path):
    root = tmp_path / "angular"
    args = SimpleNamespace(root=root, plan="c" * 64)
    key = run.jobs("measure")[0]
    scan = dict(equilibria=[0.1] * 5, missing={}, paths={})
    sample = dict(equilibria=scan["equilibria"], missing={}, sha256=run.hash_of(scan))
    scans = {key[0]: [sample]}
    for phase in run.PHASES:
        dest = run.path(root, phase, key)
        dest.parent.mkdir(parents=True)
        data = dict(
            plan=args.plan,
            phase=phase,
            key=list(key),
            scan=scan,
            rows=dict.fromkeys(r.METHODS, phase),
        )
        run.store.save(dest, data, run.LIMIT)
        assert run.read(args, phase, key, scans)[1] == data["rows"]
    with pytest.raises(ValueError, match="disagrees"):
        run.repeated(args, key, scans)
    with pytest.raises(ValueError, match="Unexpected"):
        run.collect(args, scans)
    scans[key[0]][0]["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="Foreign"):
        run.read(args, "repeat", key, scans)


def test_fixed_trajectory_keeps_steady_drive(monkeypatch):
    t = solver.torque
    mock = SimpleNamespace(
        driver=SimpleNamespace(period=np.pi / 4), follower=SimpleNamespace(period=np.pi / 8)
    )
    control = dict(
        version="constant-torque-v1",
        request={"scale": 1.0},
        span_angstrom=81.5,
        axial_angstrom=-5.75,
        clock=5,
        cold=True,
        pitches=16,
        dt_ps=0.005,
        requested_steps=134400,
        torque_pn_nm=-535.0,
        gain=1.0,
        target_driver_rad_ps=-0.02,
        ratio=0.5,
        driver_inertia_ev_ps2=1.25,
        follower_inertia_ev_ps2=5.0,
        drag_ev_ps=10.0,
        ideal_work_ev=45.0,
        initial_phase_teeth=-0.08,
        previous=33,
    )

    def integrate(mesh, params, n):
        assert mesh is mock and params[:3] == [81.5, -5.75, 1.0] and n == 134400
        assert params[5] == np.pi + 5.5 * np.pi / 8
        assert params[6] == 0.12 and params[10] == pytest.approx(np.exp(-0.01))
        assert params[11] == -535.0 / solver.EV_TO_PN_NM
        assert list(params[12:]) == [0.0, 0.0]
        trace = np.zeros((1, 14))
        trace[0, -1] = 0.12
        return trace

    monkeypatch.setattr(t, "integrate", integrate)
    monkeypatch.setattr(t, "metrics", lambda a, b: {"peak_reaction_nn": 0.0})
    before = deepcopy(control)
    result = solver.release(mock, control, 0.12)["result"]
    assert control == before and "previous" not in result and result["initial_phase_teeth"] == 0.12
    assert solver.release(mock, control, None) is None
    with pytest.raises(ValueError):
        solver.release(mock, {**control, "cold": False}, 0.12)


def test_peak_is_measured_after_release():
    trace = np.zeros((5, 14))
    trace[:, 0] = np.arange(5) * 0.005
    trace[3, 7] = 2.0
    trace[0, 13] = -0.01
    trace[3, 12] = 0.72
    row = dict(initial_phase_teeth=-0.01, peak_reaction_nn=2 * solver.EV_PER_ANGSTROM_TO_NN)
    q = solver.signature(trace, row)
    assert q["step"] == 3 and q["time_ps"] == 0.015 and q["peak_gap"] == 0.72
    trace[0, 3] = 0.1
    with pytest.raises(ValueError, match="initial"):
        solver.signature(trace, row)


def test_released_angles():
    if not run.PLAN.exists():
        pytest.skip("Waiting for the public angle plan")
    p = json.loads(run.PLAN.read_bytes())
    assert set(p["scans"]) == set(r.NAMES)
    assert p["rules"] == r.PIN and set(p["static"].values()) == {8}
    assert p["runner"] == run.digest(Path(run.__file__))
    assert p["solver"] == run.digest(Path(solver.__file__))
    assert p["scoring"] == run.digest(Path(r.__file__))
    assert all(
        len(a) == 16 and all(len(b["equilibria"]) == 5 for b in a) for a in p["scans"].values()
    )


def test_public_repeat():
    if not run.OUT.exists():
        pytest.skip("Requires the start angle launches")
    result = json.loads(run.OUT.read_bytes())
    inputs = SimpleNamespace(
        settings=run.grid.settings(
            run.trim.plan.read(run.trim.plan.RULE),
            run.f.settings(),
            run.trim.plan.read(run.service.RULE),
        ),
        record={k: result[k] for k in ("drawings", "kernels", "positions")},
    )
    table, original = run.prior(inputs, run.digest(run.exchange.OUT))
    payload = run.store.read(run.RAW, run.store.LIMIT)
    assert run.digest(run.RAW) == result["archive"] and run.hash_of(payload) == result["payload"]
    assert (
        run.digest(run.PLAN) == result["plan"]
        and run.digest(run.exchange.OUT) == result["exchange"]
    )
    assert result["attempts"] == result["repeated"] == 1280
    assert len(original) == len(payload["groups"]) == 256
    for k, row in zip(run.jobs("measure"), payload["groups"], strict=True):
        assert row["key"] == list(k)
        assert row["rows"]["unloaded"]["result"] == original[k]
    assert set(table) == set(result["grades"]) == set(r.NAMES)
    for name, panel in table.items():
        assert result["grades"][name]["methods"]["unloaded"]["passing"] == sum(
            run.grid.launches.matched(panel)
        )


def test_near_side_transfer():
    """Apply the prediction from step 33 without using move 42 for fitting."""
    angle = json.loads(run.PLAN.read_bytes())
    trials = json.loads(run.exchange.OUT.read_bytes())
    assert run.digest(run.exchange.RAW) == trials["archive"]
    scans = angle["scans"][r.TRANSFER]
    assert scans == angle["scans"][r.PRIMARY]
    decisions = {}
    for j, entry in enumerate(scans):
        zero, negative, positive, _, _ = entry["equilibria"]
        assert abs(zero - positive) != abs(zero - negative)
        reverse = abs(zero - negative) < abs(zero - positive)
        for idx, label in enumerate(r.COLD):
            decisions[j, label] = reverse == bool(idx)
    assert [j for (j, s), ok in decisions.items() if ok and s == "cold_reverse"] == [
        2,
        5,
        10,
        11,
        13,
    ]
    observed = {step: {} for step in r.motion.PANELS}
    for row in run.store.read(run.exchange.RAW, run.store.LIMIT):
        step, j, name = row["key"]
        if name != r.TRANSFER:
            continue
        for case in row["records"]:
            label = case["start"]
            if case["drive"] != "torque" or label not in r.COLD:
                continue
            data = case["result"]
            assert data["status"] == "completed" and (j, label) not in observed[step]
            assert data["positive_work_ev"] + max(0, -data["delta_energy_ev"]) <= 80
            observed[step][j, label] = data["admissible"]
    assert all(scores == decisions for scores in observed.values()) and len(decisions) == 32
