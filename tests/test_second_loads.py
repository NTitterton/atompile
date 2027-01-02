"""Keep trial counts and diagnoses stable even on shared second-split wheels."""

import json
from copy import deepcopy

import pytest

from atompile import second_loads as lab
from atompile.fetch import digest

s = lab.s


def mock_wheels():
    picks = dict(jobs={}, tickets={})
    drawings, results = {}, {}
    for start, n in s.groups():
        c, h, _, m = s.formula(n)
        # One fixed drawing per mass. Shared within and across methods.
        sites = [1, 2, n + 3]
        sha = s.e.cut.edge.stamp(sites)
        k = "second-" + sha[:12]
        group = s.key(start, n)
        job = dict(
            removed=sites,
            carbon_sha256=sha,
            loss=n,
            caps=5,
            center_change_A=0.01,
            k_A2=[51.0] * 4,
            angles_mdeg=dict.fromkeys(s.e.TAGS, 38.0),
            mass_mDa=m,
            novel=[3],
            visit=[0, 5],
        )
        picks["jobs"][k] = job
        drawings[k] = dict(**job, name=k, follower_atoms=c + h)
        d = {}
        for key in s.e.TAGS:
            angle = 39.0 if n > 7 or key != "26+" else 42.0
            d[key] = dict(
                load=1070 if key[-1] == "+" else -1070,
                status="resolved",
                valid=True,
                returns=True,
                along_mdeg=angle,
                passed=angle <= 40,
                estimate_mdeg=38.0,
            )
        results[k] = dict(
            mass_mDa=m,
            nominal_pN_nm=1070,
            valid=8,
            passed=n != 7,
            successes=8 if n > 7 else 7,
            returned=8,
            fallback=False,
            margin_mdeg=1.0 if n > 7 else -2.0,
            directions=d,
        )
        picks["tickets"][group] = dict.fromkeys(lab.contest.METHODS, k)
    return picks, drawings, results


def test_score_reused_nominations():
    p, d, r = mock_wheels()
    answer = lab.grade(p, d, r)
    assert answer["primary"] and not answer["diagnostic"]
    assert len(answer["all_eight"]) == len(answer["both"]) == 2
    assert d[answer["selected"]]["loss"] == 14
    assert answer["scores"]["league"]["all_eight"] == 2
    assert (
        answer["scores"]["league"]["signed"] == 23 and answer["comparisons"]["spring"]["same"] == 3
    )
    assert answer["signed_tests"] == 24 and answer["causes"] == dict(high=1, **{"pass": 23})
    assert answer["error_count"] == 24 and answer["mae_mdeg"] == 1.125
    for field, value in [
        ("successes", 8),
        ("passed", True),
        ("nominal_pN_nm", 1071),
        ("mass_mDa", 121998151),
        ("margin_mdeg", 0),
        ("fallback", True),
    ]:
        changed = deepcopy(r)
        changed[next(iter(changed))][field] = value
        with pytest.raises(ValueError):
            lab.grade(p, d, changed)
    for group in ["tickets", "jobs"]:
        copy = deepcopy(p)
        copy[group].pop(next(iter(copy[group])))
        with pytest.raises(ValueError):
            lab.grade(copy, d, r)
    p["jobs"][next(iter(p["jobs"]))]["angles_mdeg"]["04-"] += 0.01
    with pytest.raises(ValueError):
        lab.grade(p, d, r)


def test_failed_release_and_defined_tiebreak():
    p, d, r = mock_wheels()
    for v in r.values():
        v["directions"]["37-"].update(returns=False, passed=False)
        v.update(passed=False, successes=v["successes"] - 1, returned=7)
    answer = lab.grade(p, d, r)
    assert not answer["primary"] and answer["diagnostic"]
    assert answer["causes"]["return"] == 3
    assert d[answer["selected"]]["loss"] == 14
    table = answer["by_design"]
    first, second, last = answer["order"]
    table[first]["margin_mdeg"] = 0.5
    assert lab.selection(table)[0] == second
    table[second].update(valid=7, margin_mdeg=None)
    assert lab.selection(table)[0] == first
    table[second].update(valid=8, margin_mdeg=0.5, mass_mDa=table[first]["mass_mDa"])
    assert lab.selection(table) == sorted((first, second)) + [last]
    del table[first]
    with pytest.raises(ValueError):
        lab.selection({})


def test_stopped_kept_in_denominator():
    p, d, r = mock_wheels()
    v = r[next(iter(r))]
    v["directions"]["04+"].update(
        returns=False, valid=False, status="stopped", passed=False, along_mdeg=None
    )
    v.update(valid=7, successes=6, returned=7, margin_mdeg=None)
    report = lab.grade(p, d, r)
    assert report["causes"]["invalid"] == 1
    assert report["signed_tests"] == 24 and report["error_count"] == 23
    assert report["scores"]["spring"]["signed"] == 22


def test_full_load_archive():
    if not s.RESULT.exists():
        pytest.skip("Awaiting both Second Split force passes")
    doc = json.loads(s.RESULT.read_bytes())
    picks = lab.panel(doc["plan"], doc["picks"])
    for field in ("search", "jobs", "tickets", "menus", "controls"):
        assert picks[field] == doc[field]
    assert doc["raw"] == digest(s.RESULT.with_suffix(".json.gz"))
    assert doc["states"] == doc["repeated"]
    assert lab.grade(picks, doc["drawings"], doc["results"]) == doc["decision"]


def test_primary_requires_league_success():
    p, d, r = mock_wheels()
    for label in ("minus-10", "minus-14"):
        # A successful non-league ticket cannot rescue a failed league choice.
        old = p["tickets"][label]["spring"]
        ids = [7, 8, len(p["jobs"]) + 10]
        sha = s.e.cut.edge.stamp(ids)
        k = "second-" + sha[:12]
        p["tickets"][label]["league"] = k
        for origin in (p["jobs"], d):
            origin[k] = dict(origin[old], carbon_sha256=sha, removed=ids)
        d[k]["name"] = k
        r[k] = deepcopy(r[old])
        r[k]["directions"]["26-"].update(along_mdeg=19.0, passed=False)
        r[k].update(successes=7, passed=False, margin_mdeg=-1.0)
    a = lab.grade(p, d, r)
    assert not a["primary"] and not a["diagnostic"]
    assert a["comparisons"]["spring"]["differences"] == [0, -1, -1]
    assert a["comparisons"]["spring"]["same"] == 1
    assert a["causes"]["low"] == 2 and a["signed_tests"] == 40
    p["tickets"]["minus-10"]["league"] = p["tickets"]["minus-14"]["spring"]
    with pytest.raises(ValueError):
        lab.grade(p, d, r)


def test_recover_spring_calibration():
    _, roots = s.inputs()
    calibration = roots[s.START]["calibration"]
    for k in (calibration["k_A2"], [87.0, 84.0, 38.0, 91.0]):
        raw = s.predictions(calibration, k)
        proxy = s.e.estimates(calibration, k)
        for tag, v in raw.items():
            assert v * 1000 / 1070 * 1070 / 1000 == proxy[tag]
