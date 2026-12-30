"""Check the service launch driver and replay archived two-shaft records."""

import json
from copy import deepcopy

import pytest

from scripts.workshop import service_motion as s


def test_schedule_and_names(tmp_path):
    todo = s.assignments("measure", 0, 384)
    assert sorted(todo) == sorted(s.motion.cases(s.score.NAMES))
    assert s.assignments("repeat", 0, 384) == todo[::-1]
    for i in range(0, 384, 128):
        block = s.assignments("measure", i, i + 128)
        assert block == s.assignments("repeat", i, i + 128)[::-1]
        assert sum(k[0] == "5fs" for k in block) == 64
    for args in (("measure", True, 1), ("verify", 0, 1), ("repeat", 1, 1), ("measure", 0, 385)):
        with pytest.raises(ValueError):
            s.assignments(*args)
    for key in (("5fs", 0, "../bad"), ("5fs", True, "reference"), ("6fs", 0, "reference")):
        with pytest.raises(ValueError):
            s.path(tmp_path, "measure", key)
    for key in todo:
        assert s.path(tmp_path, "measure", key) != s.path(tmp_path, "repeat", key)
    assert len({s.path(tmp_path, "measure", key) for key in todo}) == 384


def test_cases_and_registers():
    seen = set()
    for j in range(16):
        start, _, clock = s.motion.indices(j)
        trials = list(s.cases(start))
        assert len(trials) == 8
        for mode, label, case in trials:
            assert case["start"] == start
            assert case["load_pn_nm"] == (-1070 if label.endswith("reverse") else 1070)
            assert case["cold"] == label.startswith("cold")
            seen.add((mode, label, clock))
    assert len(seen) == 128
    assert abs(next(s.f.cases(2, 0))[2]["load_pn_nm"]) == 925


def test_recover_service_drawings():
    if not s.f.parts.REFERENCE.is_file():
        pytest.skip("Need fixed teeth and bodies")
    inputs = s.prepare(False)
    assert inputs.record["common_teeth"]["atoms"] == 4768
    assert inputs.record["drawings"]["free-92"]["mass_mDa"] == 125077509
    for name, machine in inputs.meshes.items():
        for j in (0, 7, 8, 15):
            start, register, clock = s.motion.indices(j)
            rig = s.Rig(name, machine, j)
            assert rig.vector == ["S8", name, 81.5, -5.75, register]
            mode, _, case = next(s.cases(start))
            assert mode == "speed"
            args = s.f.rows.setup(rig, case, s.f.mode("5fs"))
            assert s.f.rows.duty.prepare(*args)[3] == clock


def test_receipt_rejects_crossed_groups(tmp_path, monkeypatch):
    key = ("5fs", 3, "free-92")
    tmp = s.path(tmp_path, "measure", key)
    tmp.parent.mkdir()
    inputs = s.Inputs({}, {}, {"rules": s.PIN})
    source = dict(key=list(key), phase="measure", run=inputs.record, records=[])
    s.store.save(tmp, source, s.f.LIMIT)
    with pytest.raises(ValueError, match="eight"):
        s.load(tmp_path, "measure", key, inputs)
    monkeypatch.setattr(s, "group", lambda k, a, saved: saved)
    assert s.load(tmp_path, "measure", key, inputs) == []
    with pytest.raises(ValueError, match="Different service run"):
        s.load(tmp_path, "measure", key, s.Inputs({}, {}, {"rules": "other"}))
    new_key = ("5fs", 4, "free-92")
    s.store.save(s.path(tmp_path, "measure", new_key), source, s.f.LIMIT)
    with pytest.raises(ValueError, match="Different service run"):
        s.load(tmp_path, "measure", new_key, inputs)
    with pytest.raises(ValueError, match="Incomplete"):
        s.collect(tmp_path, inputs)


def test_signed_service_launches():
    if not s.OUT.is_file() or not s.f.parts.REFERENCE.is_file():
        pytest.skip("Awaiting the service archive")
    report = s.archive("check", None, None)
    assert report["recorded"] == report["repeated"] == 3072
    assert report["nominal_pN_nm"] == 1070
    assert s.digest(s.RAW) == json.loads(s.OUT.read_bytes())["archive"]
    rows = s.store.read(s.RAW, s.store.LIMIT)
    rig = s.prepare(False)
    example = rows[0]
    assert s.group(example["key"], rig, example["records"]) == example["records"]
    for field, value in (("start", "cold_reverse"), ("drive", "torque")):
        bad = deepcopy(example["records"])
        bad[0][field] = value
        with pytest.raises(ValueError):
            s.group(example["key"], rig, bad)
    bad = deepcopy(example["records"])
    bad[4]["result"]["request"]["loads"] = [925.0]
    with pytest.raises(ValueError):
        s.group(example["key"], rig, bad)
