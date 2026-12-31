"""Mechanical checks for a supported stationary contact, plus archive replay."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_loaded_mesh import harmonic, toy

from scripts.workshop import peak_contacts as tasks

w, r = tasks.work, tasks.rules


def test_only_hub_rotations_are_projected():
    init = toy()
    frame = w.Fixed(init.driver, init.follower, init.axis)
    q = frame.zeros()
    x = frame.positions(q)
    target = x.copy()
    target[: frame.n, 0] += 0.001
    target[frame.n :, 1] += 0.002
    compute = harmonic(target)
    _, g = compute(x)
    full = init.gradient(q, x, g, 0)
    assert full[-1] != 0
    locked = frame.gradient(q, x, g, 0)
    assert locked[-1] == 0 and np.array_equal(locked[:-1], full[:-1])
    y, info = w.solver.minimize(compute, frame, w.solver.Change(frame), 0.0)
    assert info["solved"] and y[-1] == 0.0
    end = frame.positions(y)
    assert np.array_equal(end[frame.hub], x[frame.hub])
    np.testing.assert_allclose(end[~frame.hub], target[~frame.hub], rtol=0, atol=1e-7)
    shifted = w.shifted(compute, frame, x)
    expected = g[frame.n :].sum(axis=0) * r.force.NN
    assert shifted == pytest.approx(np.repeat(expected[:, None], 2, axis=1), abs=1e-10)
    with pytest.raises(ValueError):
        frame.gradient(q, x, g, 1)
    q[-1] = 1e-12
    with pytest.raises(ValueError):
        frame.positions(q)


def test_group_files():
    cfg, meta = tasks.inputs()
    assert meta["rules"] == r.PIN
    assert cfg["engine"]["library"] == w.pair.LIBRARY
    root = Path("runs/test")
    a, b = tasks.paths(root, "measure", 13)
    c, d = tasks.paths(root, "repeat", 13)
    assert a != c and b == d
    for key in (-1, 256, True):
        with pytest.raises(ValueError):
            tasks.paths(root, "repeat", key)


def test_public_control():
    if not tasks.CONTROL.is_file():
        pytest.skip("Awaiting the calibration")
    doc = json.loads(tasks.CONTROL.read_bytes())
    assert all(doc[k] == v for k, v in tasks.inputs()[1].items())
    rec = doc["control"]
    assert rec["key"] == [w.pair.CONTROL, 0.125, 1]
    assert not r.grade(rec) and rec["solver"]["solved"]
    assert rec["start"]["driver"]["sites"] + rec["start"]["follower"]["sites"] == 15792
    for key in ("fresh_energy_eV", "fresh_force_eV_A"):
        assert key in r.grade({**rec, key: 0.01})
    for key, label in (("gap", "gap"), ("reactive", "reactive")):
        fake = deepcopy(rec)
        fake["final"]["contact"][key] = 0.3 if key == "gap" else 1
        assert "final_" + label in r.grade(fake)
    fake = deepcopy(rec)
    fake["final"]["follower"]["angle_rad"] = 1e-4
    with pytest.raises(ValueError, match="angular"):
        r.grade(fake)


def test_public_events():
    if not tasks.PLAN.is_file():
        pytest.skip("Awaiting the prescribed peak list")
    doc = json.loads(tasks.PLAN.read_bytes())
    assert doc["source"] == tasks.digest(tasks.study.OUT)
    assert doc["calibration"] == tasks.digest(tasks.CONTROL)
    raw = tasks.store.read(tasks.study.RAW, tasks.store.LIMIT)
    groups = {tuple(entry["key"]): entry["rows"] for entry in raw["groups"]}
    for key, v in zip(r.launches(), doc["peaks"], strict=True):
        name, j, d, a = key
        assert v == r.event(name, j, d, a, groups[name, j, "1.25fs", d][a])


def test_public_record():
    if not tasks.REPORT.is_file():
        pytest.skip("Awaiting both relaxation traversals")
    table = json.loads(tasks.REPORT.read_bytes())
    assert table["plan"] == tasks.digest(tasks.PLAN)
    plan = json.loads(tasks.PLAN.read_bytes())
    raw = tasks.store.read(tasks.RAW, tasks.LIMIT)
    assert table["payload"] == r.stamp(raw)
    assert tasks.digest(tasks.RAW) == table["archive"]
    outcomes = r.score(plan["peaks"], raw)
    assert all(tasks.encode(table[k]) == tasks.encode(v) for k, v in outcomes.items())
    assert table["poses"] == 256 == table["valid"] + len(table["omissions"])
    assert table["traversals"] == 2
    with pytest.raises(ValueError):
        r.score(plan["peaks"], raw[::-1])
