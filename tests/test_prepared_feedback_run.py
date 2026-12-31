"""Check the motor tape and mechanical continuity with analytic and historical controls."""

import json
from copy import deepcopy

import numpy as np
import pytest
from test_torque import pair
from test_torque_rise_run import native, source

from nanollm.gears.dynamics import INERTIA_CONVERSION
from scripts.workshop import prepared_feedback as job

a, m = job.api, job.solver
signal = [1.5, 0.25, 0.75, 0.5] * 42


def problem(sign, control, inertia=8000.0, dt=0.005):
    src = dict(
        source(sign), driver_inertia_ev_ps2=inertia, dt_ps=dt, requested_steps=round(672 / dt)
    )
    trace, tape = m.integrate(pair(), src, control, signal)
    field = trace[0, 6:13].tolist() + [trace[0, 12]]
    field[-2] = 0.0
    setting = src["initial_phase_teeth"], field, dict(extra_eV=0.023, rejected=[])
    record, old = m.record(trace, tape, src)
    moment = src["follower_inertia_ev_ps2"] / INERTIA_CONVERSION
    return src, setting, record, old, trace, moment


@native
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("control", ["step", "every12", "live", "clock12"])
def test_stop_preserves_the_last_outgoing_command(sign, control):
    src, choice, row, old, trace, moment = problem(sign, control)
    grade = a.measure(row, src, choice, control, moment, signal)
    assert grade["first_failure"] == 1 and grade["steps"] == len(trace) - 1
    assert not grade["ok"] and not row["later"]
    assert old["trace"] == row["trace"] and row["boundary"] == trace[-1, :14].tolist()
    assert trace[-1, -1] == 0 and np.all(trace[:, 4] == 0)
    assert row["startup"]["impulse_pN_nm_ps"] == pytest.approx(trace[-1, 3] * 8000 * a.fb.EV * sign)
    assert row["startup"]["result"]["positive_work_ev"] == pytest.approx(4000 * trace[-1, 3] ** 2)
    if control == "step":
        np.testing.assert_array_equal(m.drive.integrate(pair(), src, choice[0]), trace[:, :14])
    changed = deepcopy(row)
    changed["commands"] = "a" * 64
    with pytest.raises(ValueError, match="commands"):
        a.measure(changed, src, choice, control, moment, signal)
    changed = deepcopy(row)
    changed["startup"]["travel"][1][2] = 0.0
    with pytest.raises(ValueError):
        a.measure(changed, src, choice, control, moment, signal)
    with pytest.raises(ValueError, match="restart"):
        a.measure(dict(row, later=[{}]), src, choice, control, moment, signal)


@native
def test_motion_continues_after_the_motor_releases():
    # A slow free rotor has no output but remains inside its phase stop.
    src, choice, row, _, trace, moment = problem(1, "every12", inertia=40_000_000.0)
    grade = a.measure(row, src, choice, "every12", moment, signal)
    assert grade["complete"] and not grade["ok"] and grade["steps"] == 403200
    assert len(row["later"]) == 2
    assert trace[16800, -1] == 1.5 and np.all(trace[16800:-1, -1] == 1.5)
    assert trace[16799, -1] < 1.5 and row["boundary"] == trace[134400, :14].tolist()
    for i in (0, 1):
        edited = deepcopy(row)
        edited["later"][i]["end"][5] += 0.001
        with pytest.raises(ValueError):
            a.measure(edited, src, choice, "every12", moment, signal)
    for index in (0, 3, 5, 6):
        edited = deepcopy(row)
        edited["boundary"][index] += 0.001
        with pytest.raises(ValueError):
            a.measure(edited, src, choice, "every12", moment, signal)
    with pytest.raises(ValueError, match="continue"):
        a.measure(dict(row, later=row["later"][:1]), src, choice, "every12", moment, signal)


@native
def test_partial_fine_step_and_no_seat():
    src, choice, row, _, _, moment = problem(-1, "every12", dt=0.00125)
    assert not a.measure(row, src, choice, "every12", moment, signal)["ok"]
    absent = None, None, dict(extra_eV=None, rejected=["unseated"])
    assert m.solve(None, None, absent, "every12", None) == (None, None)
    assert a.measure(None, src, absent, "every12", moment, signal)["steps"] == 0
    with pytest.raises(ValueError):
        m.integrate(pair(), src, "driver12", signal)
    with pytest.raises(ValueError):
        m.integrate(pair(), dict(src, dt_ps=0.01), "live", signal)


def test_repeats_and_complete_cases(tmp_path):
    key = a.GROUPS[0]
    for p in job.PHASES:
        folder = tmp_path / p
        folder.mkdir()
        row = dict(phase=p, run="marker", key=key, rows={"test": p})
        job.store.save(job.prev.path(folder, key), row, job.GROUP_LIMIT)
        assert job.read(tmp_path, p, key, "marker") == row["rows"]
        with pytest.raises(ValueError):
            job.read(tmp_path, p, key, "other")
    with pytest.raises(ValueError, match="traversal"):
        job.both(tmp_path, key, "marker")
    with pytest.raises(ValueError, match="Missing"):
        job.audit({}, None, None)


def test_archived_records():
    if not job.OUT.exists():
        pytest.skip("Awaiting the spacing comparison and the controlled panel")
    doc = json.loads(job.OUT.read_bytes())
    assert doc["protocol"] == a.PIN and doc["selection"] == job.digest(
        job.prev.OUTPUTS["calibrate"]
    )
    assert doc["reference"] == job.digest(job.prev.OUTPUTS["confirm"]) and doc[
        "archive"
    ] == job.digest(job.RAW)
    trial = job.store.read(job.RAW, job.LIMIT)
    assert job.fingerprint(trial) == doc["payload"]
    for key, item in zip(a.GROUPS, trial["records"], strict=True):
        assert list(key) == item["key"] and set(item["rows"]) == {a.label(k) for k in a.PROFILES}
    stats = doc["primary"]
    assert doc["attempts"] == 768 and 0 <= doc["steps"] <= a.LIMIT
    assert stats["starts"] == 16 and doc["all_odd"] == (stats["passes"] == 16)
    assert stats["passes"] == stats["reference"] + len(stats["gained"]) - len(stats["lost"])
    assert stats["retained"] == stats["passes"] - len(stats["gained"])
    match = json.loads(job.prev.OUTPUTS["confirm"].read_bytes())
    method = doc["choice"]["setting"]
    assert stats["reference"] == match["gears"][a.NAMES[0]]["odd"]["settings"][method]["passes"]
