"""Guard the published first choices and physical history before using extended scores."""

from copy import deepcopy

import pytest

from scripts.workshop import all_cuts as run


def ranks():
    if not run.RANKS.exists():
        pytest.skip("Waiting for the sealed lists")
    return run.study.read(run.RANKS)


def test_protocol():
    rules = run.settings()
    assert rules["new_wheels"] == 196 and rules["total"] == 207
    assert rules["nominated"] == 11


def test_all_rankings():
    saved = ranks()
    panel, picks, now = run.orderings()
    assert saved == now and run.RANKS.read_bytes() == run.encode(now)
    legacy = picks["jobs"]
    new = run.fresh_jobs(now)
    assert set(legacy) | set(new) == set(now["jobs"])
    assert not set(legacy) & set(new)
    for group, size in run.policy.COUNTS.items():
        allowed = {k for k, r in now["jobs"].items() if r["group"] == group}
        assert len(allowed) == size
        assert len(now["ranks"][group]) == 16
        for key, rank in now["ranks"][group].items():
            assert len(rank["order"]) == size and set(rank["order"]) == allowed
            assert rank["scores"] == sorted(rank["scores"], reverse=True)
            assert rank["order"][0] in legacy
            if key in run.rule.PLAYERS:
                assert key in legacy[rank["order"][0]]["players"]
    changed = deepcopy(picks)
    changed["scores"]["league"][0] += 1
    with pytest.raises(ValueError, match="scores"):
        run.policy.prepare(panel, changed)
    changed = deepcopy(picks)
    changed["predictions"]["four"]["league"]["ties"] += 1
    with pytest.raises(ValueError, match="first choice"):
        run.policy.prepare(panel, changed)
    bad = deepcopy(saved)
    bad["jobs"][next(iter(new))]["nominated"] = True
    with pytest.raises(ValueError):
        run.fresh_jobs(bad)


def test_synthetic_grades():
    plan = ranks()
    shape = run.study.read(run.study.OLD)["results"][run.rule.START]
    results = {}
    first = plan["ranks"]["four"]["league"]["order"][0]
    for k, row in plan["jobs"].items():
        result = deepcopy(shape)
        result["mass_mDa"] = run.rule.GROUPS[row["group"]][-1]
        if k != first:
            result["passed"] = False
            result["successes"] = 7
            result["directions"]["26+"]["passed"] = False
        results[k] = result
    grade = run.policy.grade(plan, results)
    assert grade["primary"] == 1 and grade["lightest"] == [first]
    assert grade["league_minus_prior"] == 0
    assert grade["groups"]["four"]["uniform"]["4"]["probability"] == 4 / 83
    assert grade["signed_loads"] == 1656 and grade["minimum_mDa"] == 121998151
    results[first]["mass_mDa"] += 1
    with pytest.raises(ValueError):
        run.policy.grade(plan, results)
    del results[first]
    with pytest.raises(ValueError):
        run.policy.grade(plan, results)


def test_original_force_report():
    if not run.experiment.OUT.exists():
        pytest.skip("Waiting for both historical traversals")
    if not run.study.f.parts.REFERENCE.exists():
        pytest.skip("Need original CAD for fixture reconstruction")
    plan = ranks()
    panel, picks = run.experiment.vote.locked(plan["picks"])
    info, _ = run.experiment.geometry(panel, picks)
    pin = run.digest(run.experiment.OUT)
    assert set(run.known(pin, picks["jobs"], info)) == set(picks["jobs"])
    with pytest.raises(ValueError):
        run.known("0" * 64, picks["jobs"], info)
    info["drawings"][next(iter(picks["jobs"]))]["follower_atoms"] -= 1
    with pytest.raises(ValueError):
        run.known(pin, picks["jobs"], info)


def test_measured_panel():
    if not run.OUT.exists():
        pytest.skip("Waiting for the other 196 wheels")
    plan = ranks()
    report = run.study.read(run.OUT)
    assert report["original"] == run.digest(run.experiment.OUT)
    assert report["raw"] == run.digest(run.RAW)
    assert report["ranks"] == run.digest(run.RANKS)
    assert report["states"] == report["repeated"] <= 196 * 17
    assert report["prior_states"] <= 11 * 17
    assert set(report["new"]) == set(run.fresh_jobs(plan))
    past = run.study.read(run.experiment.OUT)
    assert set(report["reused"]) == set(past["jobs"])
    for k in report["reused"]:
        assert report["results"][k] == past["results"][k]
    assert run.policy.grade(plan, report["results"]) == report["decision"]
    for g, group in report["decision"]["groups"].items():
        assert sum(group["histogram"]) == run.policy.COUNTS[g]
        assert 0 <= group["resolved"] <= group["size"]
        for trial in group["players"].values():
            assert trial["budget"][str(group["size"])]["best"] == group["maximum"]
