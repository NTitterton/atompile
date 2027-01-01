"""Exercise numerical factors on explicit small examples and the registered screen."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from atompile import repair_sensitivity as logic
from scripts.workshop import repair_sensitivity as study


def point(mask, trace="0"):
    return logic.s.Outcome(mask, 0, trace * 64).pack()


def test_edges():
    assert logic.wins(0, 2)
    assert not logic.wins(1, 1)
    assert not logic.wins(1, 6)
    for bad in (True, -1, 1 << 128):
        with pytest.raises(ValueError):
            logic.wins(bad, 3)
    with pytest.raises(ValueError):
        logic.swap("010", 1)
    with pytest.raises(ValueError):
        logic.swap("100", 3)


def test_order_matters():
    # One change can undo a loss. A second loss requires both other changes.
    succeeds = {
        k: {i for i in range(2) if (k[0] == "0" or k[1] == "1") and (i == 0 or k[1:] != "11")}
        for k in logic.LEVELS
    }
    report = logic.attribution(succeeds)
    assert report["primary"]["contact_grid"]["losses"] == 2
    assert report["primary"]["inertia"]["losses"] == report["primary"]["step"]["losses"] == 0
    assert sum(report["total"].values()) == 6
    assert len(report["paths"]) == 6
    assert report["paths"][0]["changes"]["inertia"]["recoveries"] == 2
    assert sum(report["average"].values()) == pytest.approx(1)
    assert report["average"]["inertia"] < 0
    with pytest.raises(ValueError):
        logic.attribution({"000": {1}})


def test_duplicate_credit_and_strict_gains():
    cfg = logic.settings()
    cases = [["p", "q", ["prior", "league"]], ["p", "r", ["prior"]]]
    rows = {"p": {}, "q": {}, "r": {}}
    for code in (*logic.LEVELS, logic.EXTRA):
        for k, v in zip(
            rows,
            [1, 5 if code == logic.EXTRA else 3, 7 if code in ("000", "001") else 6],
            strict=True,
        ):
            rows[k][code] = point(v)
    ref = {k: {s: v[s] for s in (logic.BEFORE, logic.AFTER, logic.EXTRA)} for k, v in rows.items()}
    current = [[w, {bit: rows[w][bit] for bit in logic.LEVELS}] for w in rows]
    results = logic.results(cfg, cases, ref, current)
    assert results["pooled"]["edits"] == 2 and results["pooled"]["drawings"] == 3
    assert results["prior"]["edits"] == 2 and results["league"]["edits"] == 1
    assert results["pooled"]["both_steps"] == 1 and results["pooled"]["common"] == 0
    assert results["pooled"]["results"]["111"]["broken"] == 1
    assert results["pooled"]["all_eight"] == 1
    with pytest.raises(ValueError):
        logic.grade(cases + cases[:1], rows)
    current[0][1]["111"] = point(1, "f")
    with pytest.raises(ValueError, match="trace"):
        logic.results(cfg, cases, ref, current)


def test_identical_values_are_a_control():
    inertia = {"gear": [float(1).hex(), float(1).hex()]}
    outcomes = {k: point(1) for k in logic.LEVELS}
    rows = [["gear", outcomes]]
    assert logic.check_inertia(inertia, rows) == dict(different=0, max_relative=0, changed_traces=0)
    outcomes["011"] = point(1, "a")
    with pytest.raises(ValueError, match="Identical"):
        logic.check_inertia(inertia, rows)
    inertia["gear"][1] = float(1 + 2 ** (-52)).hex()
    assert logic.check_inertia(inertia, rows)["changed_traces"] == 1


def test_roster_and_endpoints():
    cfg = logic.settings()
    plan = json.loads(study.PLAN.read_bytes())
    if plan["plan"] != logic.PIN:
        raise AssertionError("Changed protocol")
    assert plan["runner"] == study.digest(Path(study.__file__))
    assert plan["analysis"] == study.digest(Path(logic.__file__))
    assert plan["grid"] == dict(reduced=[2048, 351, 8], full=[4096, 701, 8])
    assert plan["starts"] == 458752
    assert not any(name in logic.s.STATIC.values() for name in plan["controls"])
    assert sorted(plan["inertia"]) == sorted(plan["controls"])
    assert len(plan["controls"]) == 448
    assert len(plan["cases"]) == 229
    assert sum(len(x[2]) == 2 for x in plan["cases"]) == 108
    for p in cfg["choices"]:
        cases = [v for v in plan["cases"] if p in v[2]]
        assert len(cases) == cfg["expected"][p]
        assert all(
            logic.wins(*(logic.s.Outcome.unpack(plan["controls"][w]["000"]).passed for w in (a, b)))
            for a, b, _ in cases
        )
    assert len(study.panels(plan["controls"])) == 56


def test_saved():
    if not study.FINAL.exists():
        pytest.skip("Measure every combination twice")
    archived = json.loads(study.FINAL.read_bytes())
    expected = json.loads(study.PLAN.read_bytes())
    assert archived["repeated"] == archived["recorded"] == expected["starts"]
    assert archived["plan"] == study.digest(study.PLAN) and archived["raw"] == study.digest(
        study.RAW
    )
    rows = study.search.raw(study.RAW, study.LIMIT)
    assert archived["inertia"] == logic.check_inertia(expected["inertia"], rows)
    actual = logic.results(logic.settings(), expected["cases"], expected["controls"], rows)
    assert actual == archived["grades"]
    assert actual["pooled"]["results"]["111"]["wins"] == 49
    earlier = json.loads((study.REPORTS / "protected-steps.json").read_bytes())
    for name in ("prior", "league"):
        assert actual[name]["common"] == earlier["common"]["methods"][name]["shared"]
        for label, key in (("111", "5fs"), (logic.EXTRA, "1.25fs")):
            assert (
                actual[name]["results"][label]["wins"]
                == earlier["results"][key]["overlaps"][name]["shared"]
            )
