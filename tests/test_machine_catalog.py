"""Keep isolated flex and every required launch separate in catalog searches."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import machine_catalog as m


@pytest.fixture(scope="module")
def original():
    return m.catalog(lineup="five")


def test_original_controls(original):
    assert original["inventory"] == {
        "shapes": 12,
        "settings": 60,
        "mountings": 12,
        "launches": 7680,
    }
    result = m.screen(original)
    assert result["compliance_counts"] == dict(passed=5, failed=5, unresolved=1, unmeasured=1)
    assert result["qualified_shapes"] == 11
    top = result["ranked"][0]
    assert top["name"] == "spring-ring" and top["compliance"] == "unresolved"
    assert top["torque_pN_nm"] == pytest.approx(1141.3919254)
    power = m.screen(original, goal="power")
    assert power["ranked"][0]["name"] == "fixed-240317"
    assert m.screen(original, service="both")["best_passing_starts"] == 58
    assert m.screen(original, service="torque")["qualified_shapes"] == 0


def test_do_not_presume_monotonicity(original):
    spec = dict(mass_Da=122701.6512, goal="mass", compliant=True)
    best = m.screen(original, **spec)
    assert best["filtered_shapes"] == 10 and best["examined_settings"] == 25
    assert best["qualified_shapes"] == 5 and best["qualified_settings"] == 20
    top = best["ranked"][0]
    assert top["name"] == "spring-varied" and top["mass_Da"] == 122318.586
    assert top["torque_pN_nm"] == pytest.approx(1141.389, abs=0.001)
    assert top["brake_pN_nm"] == 1200
    assert not m.screen(original, **spec, min_torque_pN_nm=1200)["ranked"]
    miss = m.screen(original, **spec, brake_pN_nm=925)
    assert not miss["ranked"] and miss["best_passing_starts"] == 31
    for load in (787.5, 1062.5):
        assert m.screen(original, **spec, brake_pN_nm=load)["qualified_shapes"] == 5


def test_static_limits_before_rounding(original):
    spec = dict(service="flex", goal="diameter")
    static = m.screen(original, **spec)
    assert static["qualified_shapes"] == static["tied_at_best"] == 5
    assert static["best_passing_starts"] is None
    top = static["ranked"][0]
    assert all(top[k] is None for k in ("torque_pN_nm", "power_nW", "input_eV", "brake_pN_nm"))
    assert not m.screen(original, **spec, diameter_nm=10.8515)["ranked"]
    assert not m.screen(original, **spec, width_nm=16.97036)["ranked"]
    assert m.screen(original, **spec, diameter_nm=top["diameter_nm"], mass_Da=top["mass_Da"])[
        "ranked"
    ] == [top]
    assert not m.screen(original, **spec, mass_Da=top["mass_Da"] - 0.001)["ranked"]
    outside = m.screen(original, mount="closer")
    assert outside["best_passing_starts"] is None and outside["examined_settings"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"service": "flex"},
        {"goal": "speed"},
        {"service": "off"},
        {"mount": "tight"},
        {"compliant": 1},
        {"mass_Da": False},
        {"width_nm": float("nan")},
        {"brake_pN_nm": 900},
        {"diameter_nm": -1},
        {"min_torque_pN_nm": float("inf")},
        {"service": "flex", "goal": "mass", "brake_pN_nm": 925},
        {"service": "flex", "goal": "mass", "min_torque_pN_nm": 0},
    ],
)
def test_invalid(original, bad):
    with pytest.raises(ValueError):
        m.screen(original, **bad)


def make_trial(passed, n, torque, power=11, energy=70):
    return dict(
        starts=n,
        passing_both=passed,
        qualified=passed == n,
        first_passed=passed,
        second_passed=passed,
        first_only=0,
        second_only=0,
        first_over_cap=0,
        second_over_cap=0,
        guaranteed_pN_nm=torque if passed == n else None,
        min_shared_power_nW=power if passed else None,
        max_shared_input_eV=energy if passed else None,
    )


def pair(speed, torque):
    return {
        "speed": make_trial(speed, 32, 800),
        "torque": make_trial(torque, 32, 810, 12, 71),
        "both": make_trial(speed + torque, 64, 800, 11, 71),
    }


def test_check_joint_rows():
    good = m.motors(pair(32, 32))
    assert good["both"]["torque_pN_nm"] == 800
    assert good["both"]["input_eV"] == 71
    bad = m.motors(pair(32, 31))
    assert bad["both"]["power_nW"] is None and bad["both"]["torque_pN_nm"] is None
    for k, v in [
        ("max_shared_input_eV", 81),
        ("guaranteed_pN_nm", 810),
        ("qualified", False),
        ("first_over_cap", 1),
        ("min_shared_power_nW", 12),
        ("first_only", 2),
    ]:
        sample = pair(32, 32)
        sample["both"][k] = v
        with pytest.raises(ValueError):
            m.motors(sample)
    sample = pair(31, 32)
    sample["speed"]["guaranteed_pN_nm"] = 0
    with pytest.raises(ValueError):
        m.motors(sample)


def test_controls_match_before_merging(original):
    row = next(x for x in original["rows"] if x["name"] == "ring" and x["load_pN_nm"] == 925)
    other = dict(row, name="963.ring", sources={"small-rim": "963.ring"})
    combined = m.combine([row, other])
    assert len(combined) == 1 and set(combined[0]["sources"]) == {"five-loads", "small-rim"}
    assert len(row["sources"]) == 1
    with pytest.raises(ValueError, match="properties"):
        m.combine([row, dict(other, mass_mDa=row["mass_mDa"] - 1)])
    with pytest.raises(ValueError, match="repeated"):
        m.combine([row, row])
    other = deepcopy(other)
    other["service"]["speed"]["count"] -= 1
    with pytest.raises(ValueError, match="Conflicting"):
        m.combine([row, other])


def read(name):
    return json.loads((Path("reports") / (name + ".json")).read_text())


def test_two_rigs_do_not_make_one_passing_machine():
    plan = read("compact-drive-plan")
    marks = {"drawings": {}}
    fixtures = {}
    for uid, x in plan["drawings"].items():
        marks["drawings"][uid] = dict(compliance="passed", mass_mDa=x["mass_mDa"])
        fixtures[uid] = dict(fixed=pair(32, 31), closer=pair(30, 32))
    rows = list(m.smaller("compact-drive", plan, marks, {"summary": fixtures}))
    db = dict(rows=rows)
    assert len(rows) == 6
    assert m.screen(db, service="speed")["ranked"][0]["mount"] == "fixed"
    assert m.screen(db, service="torque")["ranked"][0]["mount"] == "closer"
    assert not m.screen(db, service="both")["ranked"]
    assert not m.screen(db, service="speed", width_nm=16.6)["ranked"]
    assert m.screen(db, service="torque", width_nm=16.6)["qualified_shapes"] == 3
    assert not m.screen(db, diameter_nm=10.4155)["filtered_shapes"]
    assert m.screen(db, diameter_nm=10.41551)["filtered_shapes"] == 3
    static = m.screen(db, service="flex", goal="mass")
    assert static["ranked"][0]["mass_Da"] == 112304.655
    assert static["ranked"][0]["atoms"] == 13467


def test_smaller_lineup():
    plan = read("small-rim-plan")
    static = {k: dict(status="failed") for k in plan["drawings"]}
    tests = {k: {mount: pair(1, 0) for mount in x["mounts"]} for k, x in plan["drawings"].items()}
    records = dict(motion=tests, elastic=static)
    rows = list(m.smaller("small-rim", plan, records))
    assert m.inventory(rows) == dict(shapes=40, mountings=76, settings=76, launches=9728)
    assert m.screen(dict(rows=rows), mount="closer")["examined_settings"] == 36
    del tests["963.ring"]["fixed"]
    with pytest.raises(ValueError, match="mountings"):
        list(m.smaller("small-rim", plan, records))


def test_cli_and_pins(tmp_path, capsys):
    main = runpy.run_path("scripts/workshop/machine_catalog.py")["main"]
    main(["--lineup", "five", "--service", "flex", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["ranked"][0]["mass_Da"] == 122318.586
    assert data["sources"]["five-loads"] == m.PINS["five-loads"]
    main(["--lineup", "five", "--service", "both", "--brake", "925"])
    assert "No qualifying design" in capsys.readouterr().out
    (tmp_path / "five-loads-plan.json").write_text("{}")
    with pytest.raises(ValueError, match="Unverified source"):
        m.catalog(tmp_path, lineup="five")


def test_complete_measurements():
    data = m.catalog()
    assert data == m.catalog(lineup="all")
    assert data["inventory"] == dict(shapes=53, mountings=92, settings=140, launches=17920)
    overlap = [r for r in data["rows"] if len(r["sources"]) > 1]
    assert {x["name"] for x in overlap} == {"reference", "ring"}
    assert all(x["load_pN_nm"] == 925 for x in overlap)
    assert m.screen(data, brake_pN_nm=925)["examined_settings"] == 92
    assert m.screen(data, brake_pN_nm=1200)["filtered_shapes"] == 12


def test_small_and_compliant_at_same_setting():
    data = m.catalog()
    flexible = m.screen(data, service="flex", goal="mass")
    assert flexible["qualified_shapes"] == 25
    top = flexible["ranked"][0]
    assert top["name"] == "CD" and top["mass_Da"] == 112412.754
    assert flexible["compliance_counts"] == dict(passed=25, failed=26, unresolved=1, unmeasured=1)
    assert (
        m.screen(data, service="flex", goal="diameter", diameter_nm=10.416)["qualified_shapes"]
        == 19
    )
    speed = m.screen(data, service="speed", brake_pN_nm=925, goal="mass")
    assert [x["name"] for x in speed["ranked"]] == [
        "972.240317-refresh-434",
        "spring-ring",
        "reference",
    ]
    assert speed["ranked"][0]["mount"] == "closer"
    assert speed["ranked"][0]["mass_Da"] == 113866.510
    both = m.screen(data, service="speed", brake_pN_nm=925, compliant=True)
    assert both["qualified_settings"] == 0 and both["best_passing_starts"] == 31
    assert both["examined_settings"] == 44
    assert m.screen(data, service="both")["best_passing_starts"] == 58
    assert m.screen(data, service="torque")["best_passing_starts"] == 26
    assert m.screen(data, service="flex", mass_Da=112412.753, goal="mass")["ranked"] == []
