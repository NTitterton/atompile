"""Validate angular signs, early exits and continuous contact without replaying the study."""

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_torque_rise_run import pair, source

from atompile import angle_tolerance as r
from nanollm.workshop import angle_tolerance as solver
from scripts.workshop import angle_tolerance as run

native = pytest.mark.skipif(not solver.torque.LIBRARY.is_file(), reason="Build torque kernel")


@native
@pytest.mark.parametrize("sign", [-1, 1])
def test_free_driver_stops_at_the_first_slip(sign):
    values = source(sign)
    trace = solver.integrate(pair(), values, -0.02)
    assert trace[0, 13] == pytest.approx(-0.02)
    row = solver.record(trace, values)
    prep = {"extra_eV": 0.2, "rejected": []}
    grades = r.check(values, -0.02, [*trace[0, 6:12], 0, trace[0, 12]], prep, row, None)
    assert len(grades) == 1 and not grades[0]["ok"]
    assert grades[0]["status"] == "slipped"
    parts = row["intervals"]
    assert len(parts) == 1
    assert np.all(trace[:, 6:12] == 0)
    assert sign * trace[-1, 1] > 0
    assert trace[-1, 3] == pytest.approx(sign * 535 / r.EV_TO_PN_NM * trace[-1, 0] / 8000)
    broken = deepcopy(row)
    broken["intervals"].append(parts[0])
    with pytest.raises(ValueError, match="Restarted"):
        r.check(values, -0.02, [*trace[0, 6:12], 0, trace[0, 12]], prep, broken, None)


def steady(sign):
    """Synthetic uniform kinematics for scalar ledger checks, not an integrated trajectory."""
    state = source(sign)
    t = np.arange(3 * state["requested_steps"] + 1) * state["dt_ps"]
    trace = np.zeros((len(t), 14))
    phase = -0.02
    trace[:, 0] = t
    trace[:, 1] = sign * math.tau * 2 * t / 672
    trace[:, 2] = math.pi + math.pi / 8 * (state["clock"] + 0.5 + phase) - trace[:, 1] / 2
    trace[:, 5] = 535 / r.EV_TO_PN_NM * sign * trace[:, 1]
    trace[:, 12] = 1
    trace[:, 13] = phase
    return state, solver.record(trace, state)


@pytest.mark.parametrize("sign", [-1, 1])
def test_interval_ledger_and_cutoff(sign):
    values, row = steady(sign)
    field = [0] * 7 + [1]
    prep = {"extra_eV": 41.0, "rejected": []}
    grades = r.check(values, -0.02, field, prep, row, None)
    assert [q["ok"] for q in grades] == [False, True, True]
    assert grades[0]["rejected"] == ["supply"]
    assert grades[0]["supply_eV"] - grades[1]["supply_eV"] == pytest.approx(41)
    assert grades[1]["mean_torque_pN_nm"] == pytest.approx(1070, rel=1e-6)
    for field_name, idx in (
        ("end", 3),
        ("end", 0),
        ("end", 5),
        ("peak", 7),
        ("midpoint", 0),
        ("fastest", 3),
        ("largest_phase", 13),
        ("closest", 12),
        ("end", 1),
        ("end", 13),
    ):
        bad = deepcopy(row)
        bad["intervals"][1][field_name][idx] += 0.03
        with pytest.raises(ValueError):
            r.check(values, -0.02, field, prep, bad, None)
    bad = deepcopy(row)
    window = bad["intervals"][1]
    window["midpoint"][5] = window["end"][5] + 0.01
    with pytest.raises(ValueError, match="brake"):
        r.check(values, -0.02, field, prep, bad, None)
    for key in (
        "positive_work_ev",
        "delta_energy_ev",
        "ratio_fraction",
        "late_throughput",
        "peak_speed_ratio",
        "peak_phase_teeth",
        "min_r_over_sigma",
    ):
        bad = deepcopy(row)
        bad["intervals"][2]["result"][key] += 0.02
        with pytest.raises(ValueError):
            r.check(values, -0.02, field, prep, bad, None)
    row["intervals"].pop()
    with pytest.raises(ValueError, match="Missing later"):
        r.check(values, -0.02, field, prep, row, None)


def test_reattach_partial_record(tmp_path):
    key = run.jobs("measure")[0]
    identity = "f" * 64
    assert run.jobs("measure") == run.jobs("repeat")[::-1]
    for phase in run.PHASES:
        dest = run.path(tmp_path, phase, key)
        dest.parent.mkdir()
        obj = dict(run=identity, phase=phase, key=list(key), rows=dict.fromkeys(r.ANGLES, phase))
        run.store.save(dest, obj, run.LIMIT)
        assert run.read(tmp_path, phase, key, identity) == obj["rows"]
        with pytest.raises(ValueError, match="Changed launch"):
            run.read(tmp_path, phase, key, "e" * 64)
    with pytest.raises(ValueError, match="Different repeat"):
        run.repeated(tmp_path, key, identity)
    with pytest.raises(ValueError, match="Changed group"):
        run.collect(tmp_path, identity)


@pytest.mark.skipif(not run.OUT.exists(), reason="Needs the recorded angle panel")
def test_reconstruct_all_paired_grades_from_original_angles():
    report = json.loads(run.OUT.read_bytes())
    bank = run.store.read(run.RAW, run.store.LIMIT)
    earlier = run.store.read(run.seats.RAW, run.store.LIMIT)
    back = {tuple(x["key"]): x["rows"] for x in earlier["groups"]}
    assert run.digest(run.RAW) == report["archive"]
    assert run.hash_of(bank) == report["payload"]
    assert run.hash_of(bank["paths"]) == report["paths"]
    assert run.digest(run.RULE) == report["protocol"] == r.PIN
    assert report["steps"] <= 903_168_000
    for path, key in ((run, "runner"), (r, "scoring"), (solver, "solver")):
        assert run.digest(Path(path.__file__)) == report[key]
    panels = {n: {m: {step: {} for step in r.PANELS} for m in r.ANGLES} for n in r.NAMES}
    peaks = {n: {m: [0.0] * r.WINDOWS for m in r.ANGLES} for n in r.NAMES}
    steps = count = 0
    for key, group in zip(run.jobs("measure"), bank["groups"], strict=True):
        assert list(key) == group["key"]
        name, j, dt, direction = key
        reference = back[key]
        initial = reference["unloaded"]["result"]
        center = {k: reference[k]["result"]["initial_phase_teeth"] for k in ("unloaded", "middle")}
        center["nominal"] = 0.0
        assert set(group["rows"]) == set(r.ANGLES)
        for label, (method, err) in r.ANGLES.items():
            angle = center[method] + err / r.DEGREES
            arc = bank["paths"][str(j)][label]
            prep = r.seat.preparation(center["unloaded"], angle, arc)
            sample = group["rows"][label]
            panels[name][label][dt][j, direction] = r.check(
                initial, angle, arc[-1], prep, sample, None, reference.get(label)
            )
            count += 1
            for index, interval in enumerate(sample["intervals"]):
                peak = peaks[name][label]
                peak[index] = max(peak[index], interval["result"]["peak_reaction_nn"])
                steps += interval["result"]["steps"]
    assert count == report["attempts"] == report["repeated"] == r.ATTEMPTS
    assert steps == report["steps"]
    assert peaks == report["peak_nN_by_window"]
    assert run.encode({name: r.summarize(row) for name, row in panels.items()}) == run.encode(
        report["grades"]
    )
