"""The six-carbon repair and all other proposed changes share the same launch panel."""

from copy import deepcopy
from itertools import product

import pytest

from scripts.workshop import exchange_drive as d

a = d.api


def actual():
    cfg = d.rules()
    first = d.plan.read(d.plan.PLAN)["drawings"][a.PARENT]
    parent = d.plan.read(d.child.original.OUT)["results"][a.PARENT]
    edits = d.plan.read(d.child.OUT)
    draws = {a.PARENT: first, **{k: edits["drawings"][k] for k in a.NAMES[1:]}}
    static = {a.PARENT: parent, **{k: edits["results"][k] for k in a.NAMES[1:]}}
    settings = a.grid.settings(
        d.plan.read(d.plan.RULE), d.f.settings(), d.plan.read(d.service.RULE)
    )
    return cfg, settings, draws, static


def test_static_lineup():
    cfg, settings, drawings, static = actual()
    a.validate(cfg, settings, drawings, static)
    for field, other in (
        ("move", 43),
        ("mass_mDa", a.MASS - 1),
        ("driver", None),
        ("follower", drawings[a.PARENT]["follower"]),
    ):
        trial = deepcopy(drawings)
        trial[a.PRIMARY][field] = other
        with pytest.raises(ValueError):
            a.validate(cfg, settings, trial, static)
    static[a.SEARCH]["successes"] += 1
    with pytest.raises(ValueError, match="response"):
        a.validate(cfg, settings, drawings, static)
    settings["loads_pN_nm"][a.grid.SLOT] = 925
    with pytest.raises(ValueError, match="matched"):
        a.validate(cfg, settings, drawings, static)


def test_assignments_and_paths(tmp_path):
    first = d.assignments("measure")
    assert first == d.assignments("repeat")[::-1]
    assert len(first) == 128 and sorted(first) == sorted(d.motion.cases(a.NAMES))
    assert len({d.path(tmp_path, p, k) for k in first for p in d.PHASES}) == 256
    for key in (
        ("5fs", 0, "both-39-060"),
        ("5fs", False, a.PRIMARY),
        ("5fs", 16, a.PARENT),
        ("10fs", 5, a.SEARCH),
    ):
        with pytest.raises(ValueError):
            d.path(tmp_path, "measure", key)
    with pytest.raises(ValueError):
        d.assignments("bogus")
    with pytest.raises(ValueError):
        d.collect(tmp_path, None)


def test_measurement_key(tmp_path, monkeypatch):
    inputs = d.service.Inputs({}, dict.fromkeys(a.NAMES), {"dry": True})
    k = d.assignments("measure")[0]
    file = d.path(tmp_path, "measure", k)
    file.parent.mkdir()
    payload = dict(run=inputs.record, key=list(k), records=[], phase="measure")
    d.store.save(file, payload, d.f.LIMIT)
    with pytest.raises(ValueError, match="eight"):
        d.read(tmp_path, "measure", k, inputs)
    monkeypatch.setattr(d, "group", lambda key, setup, items: items)
    assert d.read(tmp_path, "measure", k, inputs) == []
    other = (*k[:2], a.PRIMARY)
    d.store.save(d.path(tmp_path, "measure", other), payload, d.f.LIMIT)
    with pytest.raises(ValueError, match="Different"):
        d.read(tmp_path, "measure", other, inputs)


def panel():
    return {
        step: {
            case: dict(
                passed=True,
                ok=True,
                blocked=False,
                status="completed",
                rejected=[],
                mean_torque_pN_nm=1000.0,
                supply_eV=50.0,
                power_nW=3.0,
                uniform_eV=30.0,
                variable_eV=4.0,
            )
            for case in product(range(16), d.motion.DRIVES, d.motion.STARTS)
        }
        for step in d.motion.PANELS
    }


def test_count_only_paired_successes():
    data = {k: panel() for k in a.NAMES}
    origin = {k: panel() for k in a.CONTROLS}
    result = a.compare(data, origin)
    assert result["passes"] and all(result["qualifies"].values())
    for k in (a.PARENT, a.SEARCH, a.LEARNED):
        row = result["paired"][k]["services"]["both"]
        assert row["passes"] == 128 and not row["qualifies"]
    key = (8, "torque", "cold_forward")
    data[a.PRIMARY]["5fs"][key].update(ok=False, blocked=True)
    report = a.compare(data, origin)
    assert report["passes"] and not report["qualifies"]["both"]
    info = report["paired"][a.PRIMARY]
    assert info["comparisons"][a.PARENT]["torque"]["lost"] == [list(key)]
    assert info["services"]["both"]["guaranteed_pN_nm"] is None
    assert info["starts"]["lost"]["torque"]["cold_forward"] == 1
    data[a.PRIMARY]["1.25fs"][4, "speed", "moving_reverse"].update(ok=False, blocked=True)
    assert not a.compare(data, origin)["passes"]
    for sample in ({}, dict(data, extra=panel())):
        with pytest.raises(ValueError, match="Missing"):
            a.compare(sample, origin)
    del origin[a.CONTROLS[0]]["5fs"][key]
    with pytest.raises(ValueError):
        a.compare(data, origin)


def test_public_rebuild():
    if not d.OUT.is_file() or not d.f.parts.REFERENCE.is_file() or not d.child.t.PICKS.exists():
        pytest.skip("Requires the motion record and original CAD")
    inputs = d.prepare(False)
    report = d.archive("check", None, None, inputs)
    assert report["recorded"] == report["repeated"] == 1024
    assert set(report["decision"]["paired"]) == set(a.NAMES)
    trial = d.store.read(d.RAW, d.store.LIMIT)
    trial[3]["records"][0]["start"] = "cold_reverse"
    with pytest.raises(ValueError):
        d.evaluate(inputs, trial)
