import math
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import duty as report
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from nanollm.gears import duty
from nanollm.gears import duty_trials as study
from nanollm.mechanics import EV_TO_PN_NM

MOUNT = dict(span=80, axial=-3, clock=1)


def unseated(plan):
    config = asdict(plan)
    config["loads"] = list(config["loads"])
    n = math.ceil(plan.pitch_ps * 8 / plan.dt_ps)
    return dict(
        version="load-steps-v1",
        schedule=config,
        dt_ps=plan.pitch_ps * 8 / n,
        span_angstrom=MOUNT["span"] + plan.span_delta,
        axial_angstrom=MOUNT["axial"] + plan.axial_delta,
        clock=(MOUNT["clock"] - plan.start) % 16,
        driver_teeth=8,
        follower_teeth=16,
        steps_per_turn=n,
        follower_inertia_ev_ps2=100.0,
        maximum_restart_tolerance_fraction=0.0,
        blocks=[],
        admissible=False,
        status="unseated",
        reason=duty.UNSEATED[0],
        credit=0.0,
        steps=0,
    )


def fixture_trace():
    # An ideal 2:1 pair with exact tracking and constant power.
    plan = duty.Duty((-900,) * 4, 20, 0.02)
    row = unseated(plan)
    row.pop("reason")
    n = row["steps_per_turn"]
    rate = -math.tau / (8 * plan.pitch_ps)
    torque = plan.loads[0] / EV_TO_PN_NM / 2
    trace = np.zeros((4 * n + 1, len(duty.COLUMNS)))
    points = trace.T
    points[0] = np.arange(4 * n + 1) * row["dt_ps"]
    points[1] = rate * points[0]
    points[2] = -0.5 * points[1]
    points[3] = -0.5 * rate
    points[6] = torque
    points[8] = 0.9
    points[9] = 2
    points[10] = points[0] * rate * torque

    def measure(x):
        return duty.measure(x, 0.5, row["follower_inertia_ev_ps2"], len(x) - 1, plan.support_nn)

    for j, load in enumerate(plan.loads):
        start, end = j * n, (j + 1) * n
        b = measure(trace[start : end + 1])
        b.update(
            load_pn_nm=load,
            drag_ev_ps=abs(load / EV_TO_PN_NM / rate) * 2,
            first_step=start,
            last_step=end,
            peak_step=start,
            start=dict(zip(duty.COLUMNS, trace[start].tolist(), strict=True)),
            end=dict(zip(duty.COLUMNS, trace[end].tolist(), strict=True)),
        )
        row["blocks"].append(b)
    total = measure(trace)
    assert total["admissible"] and all(b["admissible"] for b in row["blocks"])
    row.update(
        steps=n * 4,
        status="completed",
        admissible=True,
        credit=min(1, total["delivery_fraction"]),
        overall=total,
    )
    return row


def test_boundaries_and_conservation():
    row = fixture_trace()
    report.check_trial(row, MOUNT)
    assert row["credit"] == pytest.approx(1.0)
    for key in (
        "positive_work_ev",
        "load_work_ev",
        "net_work_ev",
        "delta_energy_ev",
        "delivery_fraction",
    ):
        changed = deepcopy(row)
        changed["blocks"][-1][key] += 0.1
        with pytest.raises(ValueError):
            report.check_trial(changed, MOUNT)
    row["blocks"][1]["start"]["omega_rad_ps"] += 0.001
    with pytest.raises(ValueError, match="discontinuous"):
        report.check_trial(row, MOUNT)


def test_pulse_pairs_remain_together():
    cfg = study.settings()
    cases = list(study.cases(cfg))
    diff = {c["case"]: 0.25 if c["sign"] > 0 else 0.0 for c in cases}
    identity = dict(plan=cfg, cases=cases)
    # Variation only between sign groups cannot affect a stratified comparison.
    assert report.sensitivity(identity, diff) == [0.125] * 2
    a = dict(
        admissible=True, credit=0.625, steps=4, blocks=[], maximum_restart_tolerance_fraction=0.0
    )
    b = dict(
        admissible=False, credit=0.0, steps=2, blocks=[], maximum_restart_tolerance_fraction=0.0
    )
    records = {}
    for c in cases:
        for res in ["regular", "refine"] if c["refine"] else ["regular"]:
            for arm in cfg["primary"]:
                records[arm, c["case"], res] = dict(
                    steady=a, light_first=a, heavy_first=a if arm == cfg["primary"][0] else b
                )
    result = report.summarize(identity, {}, records)
    assert result["primary"]["mean_credit_difference"] == 0.3125
    assert result["primary"]["paired_interval"] == [0.3125] * 2
    assert result["primary"]["left_only"] == 48
    assert result["primary"]["delivery_on_common_pass"] == [0.625, 0.625]


def test_all_unseated_roundtrip(tmp_path, monkeypatch):
    cfg = study.settings()
    plan = dict(plan=cfg, cases=list(study.cases(cfg)))
    root = tmp_path / "runs"
    dest = tmp_path / "tables"
    atomic_json(root / "study.json", plan)
    records = {}
    for name in [*cfg["beam"], *cfg["programs"]]:
        choice = dict(program=[0, 0, 80, -3, 1], mount=MOUNT, atoms=16000)
        if name in cfg["beam"]:
            choice.update(source="beam", report=cfg["reference_sha256"])
        else:
            choice.update(source="standalone", adapter=None if name == "uniform_search" else "aaa")
        atomic_json(
            root / name / "design.json",
            dict(study=digest(root / "study.json"), design=name, choice=choice),
        )
        for c in plan["cases"]:
            for res in ["regular", "refine"] if c["refine"] else ["regular"]:
                records[name, c["case"], res] = {
                    p: unseated(study.schedule(cfg, c, res, p)) for p in study.PROFILES
                }
    monkeypatch.setattr(study, "run", lambda *args: (plan, records))
    summary = report.build(root, root, dest)
    assert summary["trajectories"] == 1440
    assert summary["steps"] == 0
    assert summary["primary"]["paired_interval"] == [0.0, 0.0]
    pkg = Package(tmp_path / "snapshot")
    report.add_release(pkg, dest)
    assert pkg.totals["load_steps"]["diagnostic"] == 1440
    table = dest / "load_steps.parquet"
    data = pq.read_table(table).to_pylist()
    data[1]["admissible"] = True
    pq.write_table(pa.Table.from_pylist(data, schema=report.SCHEMA), table)
    meta = study.read(dest / "manifest.json")
    meta["sha256"] = digest(table)
    atomic_json(dest / "manifest.json", meta)
    with pytest.raises(ValueError):
        report.validate(dest)
