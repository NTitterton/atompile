"""Keep trial counts and diagnoses stable even on shared split-path wheels."""

import json
from copy import deepcopy

import pytest

from atompile import split_loads as lab
from atompile.fetch import digest

s = lab.s


def test_recover_all_reference_estimates():
    stock, _ = s.inputs()
    plan = s.read(s.CONFIG, s.PIN, 15000)
    old = s.read(s.e.RESULT, plan["sha256"], s.SIZE)
    assert len(old["jobs"]) == 10
    for name, job in old["jobs"].items():
        estimates = s.e.estimates(stock.features, job["k_A2"])
        for tag, angle in estimates.items():
            assert old["results"][name]["directions"][tag]["estimate_mdeg"] == angle


def mock_wheels():
    picks = dict(jobs={}, tickets={}, panels={})
    drawings, results = {}, {}
    for start, n in s.groups():
        c, h, _, m = s.formula(n)
        # One fixed drawing per mass. Shared within and across methods.
        sites = [1, 2, n + 3]
        sha = s.e.cut.edge.stamp(sites)
        k = "split-" + sha[:12]
        group = s.key(start, n)
        job = dict(
            removed=sites, carbon_sha256=sha, loss=n, caps=5, center_change_A=0.01, k_A2=[51.0] * 4
        )
        picks["jobs"][k] = job
        drawings[k] = dict(**job, name=k, follower_atoms=c + h, mass_mDa=m)
        d = {}
        for key in s.e.TAGS:
            angle = 39.0 if n or key != "26+" else 42.0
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
            passed=n != 0,
            successes=8 if n else 7,
            returned=8,
            fallback=False,
            margin_mdeg=1.0 if n else -2.0,
            directions=d,
        )
        picks["tickets"][group] = dict.fromkeys(s.NOMINEES, k)
        picks["panels"][group] = dict(
            mass_mDa=m,
            choices={a: dict(carbon_sha256=sha, address=[0, 2]) for a in s.NOMINEES},
            predictions={
                a: dict(
                    parent=dict.fromkeys(s.e.TAGS, 39.0), reference=dict.fromkeys(s.e.TAGS, 38.0)
                )
                for a in s.NOMINEES
            },
        )
    return picks, drawings, results


def test_score_reused_nominations():
    p, d, r = mock_wheels()
    answer = lab.grade(p, d, r)
    assert answer["primary"] and not answer["diagnostic"]
    assert len(answer["all_eight"]) == len(answer["both"]) == 2
    assert d[answer["selected"]]["loss"] == 2
    assert answer["scores"]["parent"]["all_eight"] == 8
    assert (
        answer["scores"]["parent"]["signed"] == 92
        and answer["comparisons"]["reference"]["same"] == 12
    )
    assert answer["signed_tests"] == 24 and answer["causes"] == dict(high=1, **{"pass": 23})
    assert answer["error_count"] == 288 and answer["mae_mdeg"]["parent"] == 0.125
    assert answer["mae_mdeg"]["reference"] == 1.125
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
    first = next(iter(p["tickets"]))
    for group in ["tickets", "jobs", "panels"]:
        copy = deepcopy(p)
        copy[group].pop(next(iter(copy[group])))
        with pytest.raises(ValueError):
            lab.grade(copy, d, r)
    p["panels"][first]["predictions"]["parent"]["reference"]["04-"] += 0.01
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
    assert d[answer["selected"]]["loss"] == 2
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
    assert report["signed_tests"] == 24 and report["error_count"] == 276
    assert report["scores"]["reference"]["signed"] == 88


def test_full_load_archive():
    if not s.RESULT.exists():
        pytest.skip("Awaiting both Split Paths force passes")
    doc = json.loads(s.RESULT.read_bytes())
    picks = s.locked(doc["search"])
    assert doc["raw"] == digest(s.RESULT.with_suffix(".json.gz"))
    assert doc["states"] == doc["repeated"]
    assert lab.grade(picks, doc["drawings"], doc["results"]) == doc["decision"]
