"""Paired differences must not improve by silently dropping a poor angle."""

import math
from copy import deepcopy

import pytest

from atompile import mesh_results as m
from nanollm.workshop import mesh_trials as t


@pytest.fixture()
def calibration():
    doc = t.d.read(t.pair.PILOT)
    return t.settings(), doc["row"], doc["audit"]


def test_both_holder_torques(calibration):
    cfg, row, audit = calibration
    measured = m.classify(cfg, row, audit)
    assert measured["status"] == "usable" and measured["extra_cc"]
    assert measured["flex"] == pytest.approx(341.29519, abs=1e-4)
    assert measured["rigid"] == pytest.approx(521.93348, abs=1e-4)
    assert audit["error_pN_nm"] < 0.002
    assert row["final"]["contact"]["pair"] == [2471, 11253]
    assert row["final"]["contact"]["reactive"] == 0


@pytest.mark.parametrize(
    "which,tag",
    [
        ("lag", "failed"),
        ("support", "failed"),
        ("derivative", "unresolved"),
        ("force", "unresolved"),
        ("solver", "unresolved"),
        ("hydrogen", "excluded"),
        ("interface", "excluded"),
    ],
)
def test_stops_remain_visible(calibration, which, tag):
    cfg, row, probe = calibration
    cfg = deepcopy(cfg)
    if which == "lag":
        cfg["limits"]["lag"] = 0.18
    if which == "support":
        row["final"]["driver"]["support_nN"] = 8.01
    if which == "derivative":
        cfg["limits"]["difference_pN_nm"] = 0.0001
    if which == "force":
        probe["force_error_eV_A"] = 3e-6
    if which == "solver":
        row["solver"]["solved"] = False
    if which == "hydrogen":
        row["start"]["driver"]["connectivity"]["inner"] = 2
    if which == "interface":
        row["final"]["contact"]["reactive"] = 1
    x = m.classify(cfg, row, probe)
    assert x["status"] == tag and x["reasons"]


@pytest.mark.parametrize("field", ["holder", "angle", "load", "sites", "moment", "check", "output"])
def test_inconsistent_observations(calibration, field):
    cfg, row, a = calibration
    if field == "holder":
        row["final"]["driver"]["hub_pN_nm"] += 1
    if field == "angle":
        row["lag"] += 1
    if field == "load":
        row["load_pN_nm"] = -925
    if field == "sites":
        a["sites"] -= 1
    if field == "moment":
        row["start"]["driver"]["total_pN_nm"] = math.nan
    if field == "check":
        a["derivatives"][1]["differences_pN_nm"][0] = 0.0
    if field == "output":
        row["start"]["contact"]["output_pN_nm"] += 0.2
    with pytest.raises(ValueError):
        m.classify(cfg, row, a)


def example(shift, *, bad=False, cc=False, sign=1):
    return dict(
        status="failed" if bad else "usable",
        reasons=["phase"] if bad else [],
        flex=462.5 * sign + shift,
        rigid=462.5 * sign + 2 * shift,
        extra_cc=cc,
    )


def test_intersection_and_coverage():
    records = {
        (0, 1): [example(2), example(1)],
        (0, -1): [example(-2, sign=-1), example(1, cc=True, sign=-1)],
    }
    out = m.panel(records, 925)
    assert out["full"]["change_pN_nm"] == -1
    assert out["full"]["change_percent"] == -50
    assert out["matched"]["change_in_contrast_pN_nm"] == 1
    assert out["no_extra_carbon"]["matched"] == 1
    assert out["full"]["closer"] == 2
    records[1, 1] = [example(250), example(0, bad=True)]
    changed = m.panel(records, 925)
    assert changed["full"] is None
    assert changed["matched"]["matched"] == 2
    assert changed["matched"]["relaxed"] == out["full"]
    assert changed["designs"]["indexed"]["flags"] == {"phase": 1}
    assert changed["designs"]["uniform"]["rigid_seats"] == 3


def test_absent_overlap():
    q = m.panel({(0, 1): [example(2, bad=True), example(0)]}, 925)
    assert q["full"] is None and q["matched"]["relaxed"] is None
    assert m.compare([([example(0), example(1)], 462.5)], "flex")["change_percent"] is None


def test_entire_plan_with_missing_seats():
    signals = {
        n: {"64": [[["no seat", None, None, None, None, None, None]] * 2] * 1024}
        for n in t.DRAWINGS
    }
    items = []
    for c in t.requests(signals):
        row, _ = t.pair.measure(None, None, c["drawing"], c["turn"], c["sign"], c["rigid"])
        items.append(dict(key=c["key"], record=row, check=dict(stop=row["stop"])))
    answer = m.grade(t.settings(), items)
    assert len(answer["unavailable"]) == 1024
    assert answer["directions"]["negative"]["matched"]["total"] == 256
    assert answer["driver_phase"][15]["total"] == 32
    assert answer["overall"]["designs"]["indexed"]["status"] == {"no seat": 512}
    for bad in (items[:-1], items[::-1], items + items[:1]):
        with pytest.raises(ValueError):
            m.grade(t.settings(), bad)
