"""Require a complete loading path. The full deflection is not the last increment."""

from copy import deepcopy

import pytest

from atompile import load_steps as policy


def direction(good=True):
    return dict(
        passed=good, valid=True, status="resolved", along_mdeg=30 if good else 45, returns=True
    )


def test_strict_criterion():
    perfect = {k: direction() for k in policy.TAGS}
    before = deepcopy(perfect)
    before["37+"].update(
        status="unresolved", passed=False, valid=False, along_mdeg=None, returns=False
    )
    prior = {k: dict(directions=before, successes=7) for k in policy.GEARS}
    entries = {k: {s: deepcopy(perfect) for s in policy.STEPS} for k in policy.GEARS}
    grade = policy.grade(entries, prior)
    assert grade["primary"] and grade["total"] == 64
    assert grade["wheels"][policy.PRIMARY]["steps"]["half"]["gains"] == ["37+"]
    assert len(grade["wheels"][policy.PRIMARY]["every"]) == 7
    entries[policy.PRIMARY]["fifth"]["04-"] = direction(False)
    new = policy.grade(entries, prior)
    assert not new["primary"]
    trial = new["wheels"][policy.PRIMARY]["steps"]["fifth"]
    assert trial["returns"] == 8 and trial["valid"] == 8
    assert trial["losses"] == ["04-"] and trial["peak_mdeg"] == 45
    assert trial["change_mdeg"]["04-"] == 15 and "37+" not in trial["change_mdeg"]
    entries[policy.PRIMARY]["fifth"].pop("04-")
    with pytest.raises(ValueError):
        policy.grade(entries, prior)
    entries.pop(policy.PRIMARY)
    with pytest.raises(ValueError):
        policy.grade(entries, prior)


def stop():
    point = dict(
        load=-215, change=None, entry=dict(failure="solver stopped", audit=None, record=None)
    )
    return dict(points=[point], release=None)


def test_stopped():
    case = stop()
    result = policy.signed(case, "fifth", "26-", None, {}, None)
    assert not result["valid"] and not result["passed"] and result["at"] == -215
    assert result["hashes"] == [] and result["along_mdeg"] is None
    for axis, pace in (("26+", "fifth"), ("26-", "half"), ("00", "fifth"), ("26-", "invented")):
        with pytest.raises(ValueError):
            policy.signed(case, pace, axis, None, {}, None)
    for change in ("change", "release", "extra", "missing", "record"):
        bad = stop()
        row = bad["points"][0]
        if change == "change":
            row["change"] = 0.0
        elif change == "release":
            bad["release"] = {}
        elif change == "extra":
            bad["points"].append(dict(row, load=-430))
        elif change == "record":
            row["entry"]["record"] = {}
        else:
            bad["points"] = []
        with pytest.raises(ValueError):
            policy.signed(bad, "fifth", "26-", None, {}, None)


def test_partial_results():
    failed = {k: policy.signed(stop(), "fifth", "26-", None, {}, None) for k in policy.TAGS}
    all_pass = {k: direction() for k in policy.TAGS}
    result = policy.summarize(failed, all_pass)
    assert result["valid"] == 0 and not result["passed"]
    assert result["losses"] == list(policy.TAGS)
    assert not result["change_mdeg"] and result["peak_mdeg"] is None
