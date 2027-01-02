"""Keep trial counts and diagnoses stable even on shared two-atoms wheels."""

import json
from copy import deepcopy

import pytest

from atompile import refill_loads as lab
from atompile.fetch import digest

s = lab.s


def mock_wheels():
    picks = dict(jobs={}, tickets={})
    drawings, results = {}, {}
    picks["complete"] = []
    for i, group in enumerate(["restore"] * 31 + list(s.GROUPS[1:])):
        c, h, _, m = s.formula(group)
        sites = [1, 2, i + 3]
        sha = s.e.cut.edge.stamp(sites)
        k = "refill-" + sha[:12]
        if group == "restore":
            picks["complete"].append(k)
        job = dict(
            removed=sites,
            carbon_sha256=sha,
            group=group,
            net=s.NET[group],
            seen_spring=False,
            caps=5,
            center_change_A=0.01,
            k_A2=[51.0] * 4,
            angles_mdeg=dict.fromkeys(s.e.TAGS, 38.0),
            mass_mDa=m,
            novel=[3],
            visit=i,
        )
        picks["jobs"][k] = job
        drawings[k] = dict(**job, name=k, follower_atoms=c + h)
        d = {}
        for key in s.e.TAGS:
            angle = 39.0 if i > 0 or key != "26+" else 42.0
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
            passed=i != 0,
            successes=8 if i > 0 else 7,
            returned=8,
            fallback=False,
            margin_mdeg=1.0 if i > 0 else -2.0,
            directions=d,
        )
        picks["tickets"].setdefault(group, dict.fromkeys(lab.contest.METHODS, k))
    return picks, drawings, results


def test_restoration_count_and_copied_votes():
    p, d, r = mock_wheels()
    a = lab.grade(p, d, r)
    assert a["primary"] and len(a["all_eight"]) == 33
    assert a["totals"]["restore"]["tested"] == 31
    assert a["totals"]["restore"]["nominees"] == 1
    assert len(a["totals"]["restore"]["passing"]) == 30
    assert a["scores"]["league"]["signed"] == 31 and a["comparisons"]["spring"]["same"] == 4
    assert a["selected"] == p["tickets"]["add-1"]["spring"]
    assert a["signed_tests"] == 272 and a["causes"] == {"high": 1, "pass": 271}
    assert a["error_count"] == 272 and a["by_sign"]["26+"]["mae_mdeg"] == 37 / 34
    assert a["by_sign"]["26-"]["mae_mdeg"] == 1
    for field, value in (
        ("mass_mDa", 121000000),
        ("successes", 8),
        ("passed", True),
        ("nominal_pN_nm", 1000),
        ("fallback", True),
        ("margin_mdeg", 0),
    ):
        bad = deepcopy(r)
        bad[p["complete"][0]][field] = value
        with pytest.raises(ValueError):
            lab.grade(p, d, bad)
    key = p["complete"][-1]
    for field in ("tickets", "jobs", "complete"):
        bad = deepcopy(p)
        if field == "complete":
            bad[field].pop()
        else:
            bad[field].pop(next(iter(bad[field])))
        with pytest.raises(ValueError):
            lab.grade(bad, d, r)
    p["jobs"][key]["angles_mdeg"]["04-"] += 0.01
    with pytest.raises(ValueError):
        lab.grade(p, d, r)


def test_keep_releases_and_no_failed_motions():
    p, d, r = mock_wheels()
    for name in p["complete"]:
        v = r[name]
        v["directions"]["37-"].update(returns=False, passed=False)
        v.update(passed=False, successes=v["successes"] - 1, returned=7)
    a = lab.grade(p, d, r)
    assert not a["primary"] and a["causes"]["return"] == 31
    assert a["selected"] == p["tickets"]["add-1"]["spring"]
    for i in ("add-1", "add-2", "add-3"):
        v = r[p["tickets"][i]["spring"]]
        v["directions"]["04+"].update(
            returns=False, valid=False, status="stopped", passed=False, along_mdeg=None
        )
        v.update(passed=False, successes=7, valid=7, returned=7, margin_mdeg=None)
    b = lab.grade(p, d, r)
    assert b["selected"] is None and not b["all_eight"]
    assert b["signed_tests"] == 272 and b["error_count"] == 269 and b["causes"]["invalid"] == 3
    assert b["by_sign"]["04+"]["count"] == 31


def test_drawing_outside_nominations_can_win():
    p, d, r = mock_wheels()
    for group, j in p["tickets"].items():
        if group == "restore":
            continue
        v = r[j["base"]]
        v["directions"]["26-"].update(along_mdeg=19.0, passed=False)
        v.update(successes=7, passed=False, margin_mdeg=-1.0)
    a = lab.grade(p, d, r)
    best = min(p["complete"][1:])
    assert a["primary"] and a["selected"] == best
    assert not any(v["all_eight"] for v in a["scores"].values())
    v = r[best]
    v["directions"]["26-"].update(along_mdeg=39.5)
    v["margin_mdeg"] = 0.5
    assert lab.grade(p, d, r)["selected"] != best
    p["tickets"]["restore"]["league"] = best
    b = lab.grade(p, d, r)
    assert b["scores"]["league"]["all_eight"] == 1
    assert b["comparisons"]["spring"]["differences"] == [1, 0, 0, 0]
    p["tickets"]["restore"]["league"] = p["tickets"]["add-1"]["spring"]
    with pytest.raises(ValueError):
        lab.grade(p, d, r)


def test_full_load_archive():
    if not s.RESULT.exists():
        pytest.skip("Awaiting both Two Atoms force passes")
    doc = json.loads(s.RESULT.read_bytes())
    picks = lab.panel(doc["plan"], doc["picks"])
    for field in ("search", "jobs", "tickets", "menus", "controls", "complete"):
        assert picks[field] == doc[field]
    assert doc["raw"] == digest(s.RESULT.with_suffix(".json.gz"))
    assert doc["states"] == doc["repeated"]
    assert lab.grade(picks, doc["drawings"], doc["results"]) == doc["decision"]


def test_recover_spring_calibration():
    _, roots = s.inputs()
    calibration = roots[s.START]["calibration"]
    for k in (calibration["k_A2"], [87.0, 84.0, 38.0, 91.0]):
        raw = s.predictions(calibration, k)
        proxy = s.e.estimates(calibration, k)
        for tag, v in raw.items():
            assert v * 1000 / 1070 * 1070 / 1000 == proxy[tag]
