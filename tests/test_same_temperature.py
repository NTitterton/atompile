"""Verify the three paired differences with real observations as a stand-in."""

from copy import deepcopy

import pytest

from atompile import same_temperature as check
from nanollm.workshop import thermal_repeat as t


@pytest.fixture(scope="module")
def original():
    if not t.OBSERVERS.exists() or not t.HISTORY.exists():
        pytest.skip("Need thermal input records")
    cfg, _, cases, observers = t.inputs()
    return cfg, cases, observers


def copied(cases):
    prior = check.prepared(cases)
    saved = {}
    for gear in check.GEARS:
        saved[gear] = {}
        for key in check.STEPS:
            job = check.spec(gear, key)
            arms = {n: deepcopy(prior[gear, 0.25]["arms"][n]) for n in check.m.BRANCHES}
            for row in arms.values():
                row["case"] = job["id"]
                row["steps"] = int(1500 / job["step_fs"])
            saved[gear][key] = dict(job=job, arms=arms)
    return saved


def test_difference_matches_old(original):
    cfg, cases, observers = original
    report = check.report(cfg, cases, copied(cases), observers)
    assert report["new_steps"] == 324000 and report["drives"] == 18
    for gear, row in report["gears"].items():
        changes = row["comparisons"]
        assert changes["original_reheated"] == changes["half_reheated"]
        assert changes["original_half"] == changes["half_quarter"]
        assert changes["original_half"]["half_change_mdeg"] == 0
        assert not any(changes["original_half"]["changes"].values())
        assert set(changes["original_half"]["max_abs_angle_change_mdeg"].values()) == {0}
        assert set(changes["original_reheated"]["changes"]) == set(check.reading.METHODS)
        if gear == "stock":
            assert changes["original_reheated"]["half_change_mdeg"] == pytest.approx(7.21506503074)


def test_changed_initial_state_or_missing_drive(original):
    cfg, cases, observers = original
    data = copied(cases)
    arms = data["stock"]["quarter"]["arms"]
    arms["zero"]["initial_state"] = "9" * 64
    with pytest.raises(ValueError, match="initial"):
        check.report(cfg, cases, data, observers)
    del arms["zero"]
    with pytest.raises(ValueError, match="cycle"):
        check.report(cfg, cases, data, observers)
    with pytest.raises(ValueError, match="seed"):
        check.prepared(cases[:3])
    with pytest.raises(ValueError):
        check.spec("gear", "half")
    with pytest.raises(ValueError):
        check.spec("stock", "original")


def test_interrupted_trace_has_no_stability_credit(original):
    cfg, cases, observers = original
    data = copied(cases)
    row = data["lighter"]["half"]["arms"]["positive"]
    row.update(
        end=None, endpoint=None, stop=dict(step=81, reason="energy"), samples=row["samples"][:2]
    )
    out = check.report(cfg, cases, data, observers)
    sample = out["gears"]["lighter"]
    assert out["new_steps"] == 324000 - 12000 + 80
    compare = sample["comparisons"]["original_half"]
    assert compare["half_change_mdeg"] is None and compare["late_change_mdeg"]["positive"] is None
    assert compare["max_abs_angle_change_mdeg"]["positive"] is None
    assert compare["changes"]["tail"] == ["positive"]
    assert sample["trials"]["half"]["scores"]["positive"]["correct"] == 0
