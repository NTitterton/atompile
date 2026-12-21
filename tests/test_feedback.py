"""Validate controller search, the three commands and matched replay conditions."""

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def exp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("feedback")


def test_fresh_sets_and_action_space(exp):
    d = exp.settings()
    mb = exp.base.setup()
    assert len(exp.menu(d)) == 30 and all((s or r) for i, s, r in exp.menu(d))
    layout = (*mb["benchmark"][:5], 1.2, 1.4, 1.5)
    controls = exp.menu(d)[:3]
    schedules = {
        load: (float(i), 0.5) for i, load in zip((0.1, 0.2, 0.3), d["commands"], strict=True)
    }
    prior = set()

    def ident(t):
        return t.start, t.dx, t.dz, t.scale

    for k in ["development", "validation", "test"]:
        prior.update(ident(t) for i, t in exp.base.frames(mb, k).items() if i != 0)
    fresh = {}
    for phase, n in (
        ("development", 279),
        ("validation", 51),
        ("profile", 3),
        ("test", 264),
        ("duration", 36),
    ):
        jobs = list(
            exp.schedule(
                d, layout, phase, controls if phase == "validation" else controls[:1], schedules
            )
        )
        assert len(jobs) == len({exp.fingerprint(j.contract()) for j in jobs}) == n
        current = {}
        for j in jobs:
            (k, z, g), i, t = j.task
            assert (k, z) == layout[3:5]
            load = t.request().loads[0]
            want = layout[5 + d["commands"].index(load)]
            assert g == t.design.gain == (1.5 if j.arm == "maximum" else want)
            assert j.profile == (schedules[load] if j.arm == "tape" else None)
            if j.arm in ("scheduled", "maximum"):
                assert j.control == exp.OPEN
            else:
                assert j.control in (exp.menu(d) if phase == "development" else controls)
            if i in current:
                assert ident(t) == current[i]
            elif i != 0:
                current[i] = ident(t)
        if phase == "profile":
            assert [j.task[1] for j in jobs] == [0, 5, 7]
            assert [j.task[2].request().loads[0] for j in jobs] == d["commands"]
        if phase in ("validation", "test"):
            assert len(set(current.values())) == len(current) == 8 * d[phase]["blocks"]
            assert not set(current.values()) & prior
            prior.update(current.values())
            fresh[phase] = current
        if phase == "duration":
            assert current == {i: fresh["test"][i] for i in (1, 5, 7)}


def test_profile_padding_and_hash(exp):
    g = exp.motor.Governor(0.05, 10, 0)
    trace = np.zeros((16, 18))
    trace[:-1, -1] = np.repeat([1.3, 0.5, 1.4], 5)
    record = dict(
        dt_ps=0.01,
        requested_steps=25,
        gain=1.2,
        readings=3,
        action_sha256=exp.motor.signature([1.3, 0.5, 1.4]),
    )
    assert exp.profile_values(trace, g, record, 5) == [1.3, 0.5, 1.4, 1.2, 1.2]
    assert exp.profile_values(None, g, dict(record, readings=0), 5) == [1.2] * 5
    with pytest.raises(ValueError):
        exp.profile_values(trace, g, record, 6)
    trace[0, -1] = 0.0
    with pytest.raises(ValueError):
        exp.profile_values(trace, g, record, 5)


def test_initial_lock_and_wrong_shared_control(exp):
    a = dict(bias_torque_pn_nm=-12.0, energy_error_ev=1e-5, steps=250)
    b = dict(torque_pn_nm=-12.0, energy_error_ev=1.0000001e-5, steps=250)
    exp.constant(a, b)
    for r in [
        dict(a, steps=249),
        dict(a, bias_torque_pn_nm=12.0),
        dict(a, energy_error_ev=1.01e-5),
    ]:
        with pytest.raises(ValueError):
            exp.constant(r, b)
    cfg = exp.settings()
    first = next(exp.schedule(cfg, exp.base.setup()["benchmark"], "development"))
    assert first.arm == "scheduled"
    assert exp.fingerprint(first.contract()) != exp.fingerprint(
        replace(first, arm="tape").contract()
    )


def test_controller_grader_on_every_published_support_trial(exp):
    import csv

    results = importlib.import_module("feedback_results")

    def parse(v):
        if not v:
            return None
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v)
        except ValueError:
            return v

    cases = []
    with Path("reports/drive-support.csv").open() as f:
        for row in csv.DictReader(f):
            m = {k: parse(v) for k, v in row.items()}
            m.update(
                failures=row["failures"].split(),
                minimum_gain=m["gain"],
                maximum_gain=m["gain"],
                bias_torque_pn_nm=m["torque_pn_nm"],
                mean_gain=m["gain"],
                peak_motor_pn_nm=abs(m["torque_pn_nm"]),
                capped_steps=0,
                zero_steps=0,
                request=dict(pitch_ps=m["pitch_ps"]),
            )
            results.verify_work(m)
            cases.append(dict(run=m, index=int(m["index"])))
    assert len(cases) == 557
    assert results.drive_stats(cases[-24:])["passed"] == 1
    successful = next(q["run"] for q in cases if q["run"]["admissible"])
    for key in (
        "energy_error_ev",
        "net_work_ev",
        "credit",
        "delivery_fraction",
        "bias_torque_pn_nm",
        "peak_reaction_nn",
        "halfway_follower_turns",
        "final_travel_angstrom",
    ):
        with pytest.raises(ValueError):
            results.verify_work(dict(successful, **{key: successful[key] + 0.1}))
    with pytest.raises(ValueError):
        results.verify_work(dict(successful, admissible=False))
    results.verify_work(
        dict(status="unseated", admissible=False, credit=0, steps=0, failures=["unseated"])
    )


def test_checked_controller_panel_and_replay(exp):
    results = importlib.import_module("feedback_results")
    record = results.replay(Path("reports"))
    assert (record["through"], record["trials"], record["steps"]) == ("duration", 633, 653952000)
    test = record["test"]["steps"]
    selected = test["0.005"]["contrasts"]["active_minus_scheduled"]
    assert (selected["n"], selected["gained"], selected["lost"], selected["common"]) == (
        32,
        7,
        2,
        13,
    )
    assert selected["difference"] == pytest.approx(0.13214919799837882)
    assert (
        selected["left_common"]["delivery_fraction"] < selected["right_common"]["delivery_fraction"]
    )
    for group in test.values():
        for arm, passes in (("active", 20), ("scheduled", 15), ("tape", 11), ("maximum", 10)):
            m = group["arms"][arm]
            assert m["n"] == 32 and m["passed"] == passes
            assert m["conditions"]["reverse"]["passed"] == 0
            assert m["passed_ids"] == test["0.005"]["arms"][arm]["passed_ids"]
        assert group["arms"]["active"]["conditions"]["overload"]["passed"] == 5
    for trial in record["duration"]["steps"].values():
        assert trial["arms"]["active"]["passed_ids"] == [0, 1]
    for command in exp.settings()["commands"]:
        rule, tape = results.controls(command)
        assert rule.interval_ps == 1 and all(0 <= v <= 1.5 for v in tape)
