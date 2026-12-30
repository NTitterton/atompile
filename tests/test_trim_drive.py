"""The winner and probe always run. Keep every additional tie exactly once."""

import json
from copy import deepcopy

import pytest

from scripts.workshop import trim_drive as s


def test_frozen_groups(tmp_path):
    for names in (sorted(s.score.FIXED), sorted((*s.score.FIXED, "mean-36", "weakest-36"))):
        todo = s.assignments("measure", names)
        assert sorted(todo) == sorted(s.motion.cases(names))
        assert s.assignments("repeat", names) == todo[::-1]
        assert len(todo) == 32 * len(names)
        assert all(
            s.path(tmp_path, "measure", key) != s.path(tmp_path, "repeat", key) for key in todo
        )
    for names in (
        [],
        [s.score.PRIMARY],
        [*s.score.FIXED],
        sorted((*s.score.FIXED, "both-30")),
        sorted((*s.score.FIXED, s.score.PRIMARY)),
    ):
        with pytest.raises(ValueError):
            s.assignments("measure", names)
    for key in (("5fs", 0, "../bad"), ("5fs", True, s.score.PRIMARY), ("6fs", 0, s.score.PROBE)):
        with pytest.raises(ValueError):
            s.path(tmp_path, "measure", key)


def test_prior_replay(tmp_path, monkeypatch):
    actual = s.bend
    monkeypatch.setattr(actual, "OUT", tmp_path / "r.json")
    monkeypatch.setattr(actual, "RAW", tmp_path / "p.json.gz")
    actual.op.archive(actual.RAW, {"mock": True}, True)
    v = dict(raw=s.digest(actual.RAW), decision=dict(drive=sorted(s.score.FIXED)))
    actual.OUT.write_bytes(s.encode(v))
    pin = s.digest(actual.OUT)
    monkeypatch.setattr(actual, "evaluate", lambda info, raw: v if info and raw["mock"] else {})
    assert s.qualify({"mock": True}, pin) == sorted(s.score.FIXED)
    with pytest.raises(ValueError, match="prior"):
        s.qualify({}, pin)
    actual.RAW.write_bytes(b"changed")
    with pytest.raises(ValueError, match="static archive"):
        s.qualify({}, pin)


def test_cases_and_registers():
    seen = set()
    for j in range(16):
        start, _, clock = s.motion.indices(j)
        trials = list(s.service.cases(start))
        assert len(trials) == 8
        for mode, label, case in trials:
            assert case["start"] == start
            assert case["load_pn_nm"] == (-1070 if label.endswith("reverse") else 1070)
            assert case["cold"] == label.startswith("cold")
            seen.add((mode, label, clock))
    assert len(seen) == 128
    assert abs(next(s.f.cases(2, 0))[2]["load_pn_nm"]) == 925


def test_receipt_rejects_trim_groups(tmp_path, monkeypatch):
    key = ("5fs", 3, "mean-30")
    tmp = s.path(tmp_path, "measure", key)
    tmp.parent.mkdir()
    inputs = s.Inputs({}, {"mean-30": None}, {"rules": s.PIN})
    source = dict(key=list(key), phase="measure", run=inputs.record, records=[])
    s.store.save(tmp, source, s.f.LIMIT)
    with pytest.raises(ValueError, match="eight"):
        s.load(tmp_path, "measure", key, inputs)
    monkeypatch.setattr(s, "group", lambda k, a, saved: saved)
    assert s.load(tmp_path, "measure", key, inputs) == []
    with pytest.raises(ValueError, match="Different trim run"):
        s.load(tmp_path, "measure", key, s.Inputs({}, {"mean-30": None}, {"rules": "other"}))
    new_key = ("5fs", 4, "mean-30")
    s.store.save(s.path(tmp_path, "measure", new_key), source, s.f.LIMIT)
    with pytest.raises(ValueError, match="Different trim run"):
        s.load(tmp_path, "measure", new_key, inputs)
    with pytest.raises(ValueError, match="Incomplete"):
        s.collect(tmp_path, inputs)


def test_signed_trim_launches():
    if not s.OUT.is_file() or not s.f.parts.REFERENCE.is_file():
        pytest.skip("Awaiting the trim archive")
    report = s.archive("check", None, None, s.digest(s.bend.OUT))
    assert report["recorded"] == report["repeated"] == 256 * len(report["drawings"])
    assert report["nominal_pN_nm"] == 1070
    assert s.digest(s.RAW) == json.loads(s.OUT.read_bytes())["archive"]
    rows = s.store.read(s.RAW, s.store.LIMIT)
    rig = s.prepare(False, s.digest(s.bend.OUT))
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
