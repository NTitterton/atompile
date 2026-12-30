"""Qualify both modes independently, preserving empty budgets and exact ties."""

from copy import deepcopy
from itertools import product

import pytest

from atompile import crossed_gears as a
from atompile import crossed_scores as api
from scripts.workshop import grade_crossed as g


def panel():
    starts = list(product(range(16), a.motion.DRIVES, a.motion.STARTS))
    return {
        k: {
            p: {
                case: dict(
                    passed=True,
                    ok=True,
                    blocked=False,
                    status="completed",
                    rejected=[],
                    mean_torque_pN_nm=900.0,
                    supply_eV=50.0,
                    power_nW=10.0,
                    uniform_eV=32.0,
                    variable_eV=6.0,
                )
                for case in starts
            }
            for p in a.motion.PANELS
        }
        for k in a.NAMES
    }


def example():
    data = panel()
    grades = {
        n: dict(mass_mDa=a.MASSES[b], nominal_pN_nm=1070, passed=True, successes=8)
        for n, (b, _) in a.SCHEDULE.items()
    }
    parents = {n: deepcopy(data[n + "-uniform"]) for n in a.NEW}
    marks = {k: dict(mass_mDa=a.MASSES[k] - 416608, passes=8, compliant=True) for k in a.NEW}
    low = {code: deepcopy(data[a.CONTROL + "-" + code]) for code in a.PROGRAMS}
    return data, grades, parents, marks, low


def test_no_static_grade_transfer():
    items = example()
    data, grades, _, _, low = items
    same = api.grade(*items)
    before = same["budgets"]["six"]["both"]
    assert before["all"]["lightest"] == ["search-296-indexed", "search-296-uniform"]
    assert before["all"]["best"] == list(a.NAMES)
    for k, q in grades.items():
        if k.startswith("search"):
            q.update(successes=7, passed=False)
    key = (13, "torque", "cold_reverse")
    for k in ("free-92-indexed", "free-92-uniform", "search-296-indexed"):
        data[k]["5fs"][key]["ok"] = False
    low["uniform"]["1.25fs"][key]["ok"] = False
    after = api.grade(*items)
    speed = after["budgets"]["six"]["speed"]["budgets_Da"]
    both = after["budgets"]["six"]["both"]["budgets_Da"]
    for name in ("116000", "126000"):
        assert both[name] == dict(
            best=[], qualified=[], peak_floor_pN_nm=None, lightest=[], lightest_mDa=None
        )
    assert speed["126000"]["best"] == ["free-92-indexed", "free-92-uniform"]
    assert both["129000"]["peak_floor_pN_nm"] == 900.0
    assert both["129000"]["lightest"] == ["ring-94-indexed", "ring-94-uniform"]
    assert after["brake_change"]["indexed"]["both"]["lost"] == [list(key)]
    assert after["brake_change"]["uniform"]["torque"]["gained"] == [list(key)]
    assert after["versus_parent"]["free-92-indexed"]["torque"]["change"] == -1
    assert after["budgets"]["paired"]["both"]["all"]["lightest"] == ["free-92"]


def test_worst_case_over_drives_and_steps():
    all_items = example()
    record = all_items[0]["free-92-indexed"]["1.25fs"][3, "speed", "cold_forward"]
    record["mean_torque_pN_nm"] = 851.25
    report = api.grade(*all_items)
    scores = report["drawings"]["free-92-indexed"]["services"]
    assert scores["both"]["guaranteed_pN_nm"] == 851.25
    assert scores["torque"]["guaranteed_pN_nm"] == 900
    assert report["budgets"]["transplants"]["both"]["budgets_Da"]["126000"]["best"] == [
        "free-92-uniform"
    ]
    for key, value in (("mass_mDa", 125077509), ("successes", 7), ("nominal_pN_nm", 925)):
        changed = deepcopy(all_items[1])
        changed["free-92-indexed"][key] = value
        with pytest.raises(ValueError):
            api.grade(all_items[0], changed, *all_items[2:])
    all_items[3]["ring-94"]["passes"] = 7
    with pytest.raises(ValueError):
        api.grade(*all_items)


def test_existing_reference_and_assignments():
    plan = g.fixed(g.plan.PLAN, g.move.PIN)
    rules = g.fixed(g.plan.RULE, g.plan.PIN)
    settings = g.plan.f.settings()
    original = g.controls(rules, settings, plan["drawings"])
    assert a.motion.describe(original)["passing_both"] == 111
    plan["drawings"]["search-296-indexed"]["follower"] = "other"
    with pytest.raises(ValueError):
        g.controls(rules, settings, plan["drawings"])
    with pytest.raises(ValueError):
        g.assemble({})
    with pytest.raises(ValueError):
        g.fixed(g.plan.PLAN, g.plan.PIN)


def test_published_scores():
    if not g.OUT.is_file():
        pytest.skip("Requires the crossed and parent runs")
    out = g.plan.read(g.OUT)
    assert g.encode(g.report(out["sources"])) == g.OUT.read_bytes()
    assert out["transfers"] == all(v > 0 for v in out["primary"].values())
