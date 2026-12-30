"""Connect the measurements at fixed composition without requiring a new motion run."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import balanced_archive as data

drive = data.drive
power = drive.run
read = drive.reader


def test_connect():
    plan = json.loads(power.PLAN.read_bytes())
    controls = power.b.checked(power.b.PLAN, power.NOMINATIONS)
    rules = power.b.settings()
    read.connect(plan, controls, rules)
    plan["drawings"]["CD"]["shaft_A"] += 0.00001
    with pytest.raises(ValueError, match="structure"):
        read.connect(plan, controls, rules)
    plan["drawings"]["CD"]["shaft_A"] -= 0.00001
    plan["selection"]["novel"] = 9
    with pytest.raises(ValueError, match="selection"):
        read.connect(plan, controls, rules)


def test_plan_payload():
    tab = drive.definition("a" * 64)
    db = SimpleNamespace(batches=lambda config, split: tab.to_batches())
    plan, rules, sha = read.task(db)
    assert plan == json.loads(power.PLAN.read_bytes()) and rules == power.f.settings()
    assert sha == "a" * 64
    changed = tab.set_column(0, "plan_json", [["{}"]])
    with pytest.raises(ValueError, match="Different"):
        read.task(SimpleNamespace(batches=lambda config, split: changed.to_batches()))


def test_same_carbon_drawing():
    plan = json.loads(power.PLAN.read_bytes())
    stock = read.gears.Stock(*(t.to_pylist() for t in data.g.stock()))
    choices = data.g.plans()
    selected = data.g.attempts(choices)[1]
    for name, uid in plan["selection"]["selected"].items():
        body = plan["drawings"][name]
        trial = dict(
            id=uid,
            study="compact",
            mask=975,
            body_carbons=selected[uid],
            carbon_sha256=uid,
            follower=body["follower"],
            pair_mDa=body["mass_mDa"],
            sites=body["atoms"],
            diameter_A=104.15504691515855,
        )
        v = read.rotor(plan, trial, stock, name)
        assert v.name == name and v.mounts[0] == ("fixed", 81.5)
        assert v.pair_mDa == body["mass_mDa"] and v.starts == 8
        assert v.mesh.follower.inertia == body["moment_Da_A2"]
        with pytest.raises(ValueError, match="shape"):
            read.rotor(plan, dict(trial, mask=963), stock, name)


def test_replay_control(tmp_path):
    # Copy the older stock control into all three roles, at its original spacing.
    old = power.drive.previous()
    spec = power.f.settings()
    ref = "963.reference"
    plan = json.loads(power.PLAN.read_bytes())
    rig = power.drive.active(("5fs", ref, "fixed", 0))
    for name in read.joint.NAMES:
        v = plan["drawings"][name]
        v["moment_Da_A2"] = rig.machine.follower.inertia
        v["mounts"]["closer"] = v["mounts"]["fixed"]
    rows = [
        dict(key=list(key), records=old[key[0], ref, "fixed", key[-1]]) for key in power.groups()
    ]
    stamp = read.digest(power.c.encode(rows).decode())
    packed = drive.launch_table(plan, rows)
    assert len(packed) == 768
    pq.write_table(packed, tmp_path / "samples.parquet", row_group_size=37)
    launches = pq.read_table(tmp_path / "samples.parquet", use_threads=False).to_pylist()
    observed = read.restore(launches, plan, spec, stamp)
    assert observed == rows
    results = read.joint.measurements(plan, spec, observed)
    for v in results.values():
        for mount in read.joint.MOUNTS:
            assert v[mount]["both"]["starts"] == 64
            assert np.isclose(
                v[mount]["both"]["mean_with_zeros_pN_nm"],
                results["CD"]["fixed"]["both"]["mean_with_zeros_pN_nm"],
            )
    with pytest.raises(ValueError, match="history"):
        read.restore(launches[:-8], plan, spec, stamp)
    for field, value in (
        ("span_angstrom", 80.0),
        ("opening", 7),
        ("candidate", 13),
        ("within_budget_pass", not launches[0]["within_budget_pass"]),
    ):
        altered = deepcopy(launches[0])
        altered[field] = value
        with pytest.raises(ValueError):
            read.restore([altered, *launches[1:]], plan, spec, stamp)


@pytest.mark.skipif(not power.MOTION.is_file(), reason="Waiting for compact launch verification")
def test_replay_real_drive():
    items = dict((key, t) for key, split, t in drive.tables())
    assert len(items["launches"]) == 768
    db = SimpleNamespace(batches=lambda config, split: items[config].to_batches())
    plan, rules, stamp = read.task(db)
    rows = read.restore(items["launches"].to_pylist(), plan, rules, stamp)
    motion = json.loads(power.MOTION.read_bytes())
    assert read.joint.measurements(plan, rules, rows) == motion["summary"]


@pytest.mark.skipif(not data.PROOF.exists(), reason="Waiting for matched static and drive archive")
def test_published_drive():
    check = json.loads(data.PROOF.read_bytes())
    motion = json.loads(power.MOTION.read_bytes())
    joint = json.loads(power.RESULT.read_bytes())
    assert check["drive"]["plan"] == read.PLAN
    assert check["drive"]["winners"] == joint["winners"]
    assert check["drive"]["steps"] == motion["steps"]
    assert check["drive"]["starts"] == 768
    assert check["drive"]["payload"] == motion["payload"]
    assert 0 <= check["drive"]["poses"] <= 48
