"""Pair all starts, preserving the mass ceiling and every static disqualification."""

from itertools import product

import pytest

from scripts.workshop import grade_trim as g

api, a = g.api, g.s


def panel(names):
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
        for k in names
    }


def problem(ties=False):
    doc = g.fixed(g.plan.PLAN, g.move.PIN)
    rows = {}
    for name, x in doc["profiles"].items():
        passed = name == a.PRIMARY or ties and name in ("both-34", "both-33")
        rows[name] = dict(
            mass_mDa=x["mass_mDa"],
            passed=passed,
            successes=8 if passed else 7,
            returned=8,
            nominal_pN_nm=1070,
        )
    if ties:
        doc["profiles"]["both-33"]["mass_mDa"] = rows["both-33"]["mass_mDa"] = rows["both-34"][
            "mass_mDa"
        ]
    choice = a.grade(doc["profiles"], doc["controls"], rows)
    loads = dict(results=rows, decision=choice)
    return doc, loads, panel(a.parents.NAMES), panel(choice["drive"])


def test_nominees_and_drives():
    doc, loads, prior, fresh = problem()
    out = api.grade(doc, loads, prior, fresh)
    assert set(out["selected"]) == set(a.FIXED)
    assert all(out["qualifies"].values())
    leaders = out["budgets"]["pooled"]["both"]
    assert leaders["all"]["lightest"] == [a.PRIMARY]
    assert leaders["matched"]["lightest_mDa"] is None
    assert not leaders["small"]["qualified"]
    assert out["drawings"][a.PROBE]["services"]["both"]["passes"] == 128
    assert not out["drawings"][a.PROBE]["services"]["both"]["qualifies"]
    lost = (1, "speed", "cold_forward")
    won = (2, "torque", "moving_reverse")
    fresh[a.PRIMARY]["5fs"][lost].update(ok=False, blocked=True)
    prior["free-92"]["1.25fs"][won].update(ok=False, blocked=True)
    result = api.grade(doc, loads, prior, fresh)
    compare = result["comparisons"][a.PRIMARY]["free-92"]["both"]
    assert compare["lost"] == [list(lost)] and compare["gained"] == [list(won)]
    assert result["qualifies"] == dict(speed=False, torque=True, both=False)
    assert result["budgets"]["trimmed"]["both"]["all"]["peak_floor_pN_nm"] is None


def test_preserve_ties_and_scores():
    doc, loads, prior, fresh = problem(ties=True)
    out = api.grade(doc, loads, prior, fresh)
    x = out["budgets"]["pooled"]["both"]["matched"]
    assert x["lightest"] == x["best"] == ["both-33", "both-34"]
    assert x["peak_floor_pN_nm"] == 900
    loads["decision"]["passes"] = False
    with pytest.raises(ValueError):
        api.grade(doc, loads, prior, fresh)
    loads["decision"]["passes"] = True
    fresh.pop("both-33")
    with pytest.raises(ValueError):
        api.grade(doc, loads, prior, fresh)


def test_files():
    with pytest.raises(ValueError, match="receipt"):
        g.fixed(g.plan.PLAN, "0" * 64)
    with pytest.raises(ValueError, match="complete"):
        g.assemble({})


def test_published():
    if not g.OUT.exists():
        pytest.skip("Awaiting the complete static and drive comparison")
    out = g.plan.read(g.OUT)
    assert g.encode(g.report(out["sources"])) == g.OUT.read_bytes()
