"""Only a truly successful self-play drawing can count as the primary result."""

from copy import deepcopy

import pytest

from scripts.workshop import cut_load_test as run

score, rule = run.score, run.c


def examples():
    group = "four"
    mass = rule.GROUPS[group][-1]
    reference = run.study.read(run.study.OLD)["results"][rule.START]
    good = dict(reference, mass_mDa=mass)
    bad = deepcopy(good)
    bad["directions"]["26-"]["passed"] = False
    bad.update(passed=False, successes=7)
    jobs = {
        "first": dict(group=group, players=["league"]),
        "second": dict(group=group, players=[x for x in rule.PLAYERS if x != "league"]),
    }
    drawings = {k: dict(mass_mDa=mass) for k in jobs}
    return jobs, drawings, dict(first=bad, second=good)


def test_one_winner_cannot_rescue_another():
    jobs, drawings, data = examples()
    result = score.grade(jobs, drawings, data)
    assert not result["primary"] and result["qualifying"] == ["second"]
    assert result["signed_tests"] == 16 and result["minimum_mDa"] == 121998151
    assert result["methods"]["four"]["league"]["signs"] == 7
    data["first"] = data["second"]
    assert score.grade(jobs, drawings, data)["lightest"] == ["first", "second"]
    assert score.grade(jobs, drawings, data)["primary"]


def test_no_pass_and_no_nomination():
    jobs, drawings, data = examples()
    data["second"] = data["first"]
    result = score.grade(jobs, drawings, data)
    assert result["minimum_mDa"] is None and not result["passes"]
    assert not score.grade({}, {}, {})["primary"]


def test_require_every_player_and_the_right_mass():
    for fault in ("missing", "mass", "sign", "extra", "twice", "assignment", "return"):
        jobs, drawings, data = examples()
        if fault == "missing":
            del data["second"]
        if fault == "mass":
            drawings["first"]["mass_mDa"] += 1
        if fault == "sign":
            del data["second"]["directions"]["26+"]
        if fault == "extra":
            data["other"] = data["second"]
        if fault == "twice":
            jobs["second"]["players"].append("league")
        if fault == "assignment":
            jobs["second"]["players"].pop()
        if fault == "return":
            data["second"]["directions"]["26+"]["returns"] = False
        with pytest.raises((ValueError, KeyError)):
            score.grade(jobs, drawings, data)


def test_nominal_estimate():
    run.study.metadata()
    _, features = run.study.start()
    assert run.settings()["nominal_pN_nm"] == 1070
    profile = score.estimates(features, features)
    for k, angle in features["angles_mdeg"].items():
        assert profile[k]["deflection_mdeg"] * 1.07 == pytest.approx(angle)
    assert score.estimates(features, dict(k_A2=None)) == profile


def test_selected():
    if not run.study.VOTES.is_file():
        pytest.skip("Awaiting recommendations")
    panel, choices = run.vote.locked(run.digest(run.study.VOTES))
    info, gears = run.geometry(panel, choices)
    assert set(gears) == set(choices["jobs"])
    assert sum(len(v["players"]) for v in info["jobs"].values()) == 28
    assert all(not x["fallback"] for x in info["profiles"].values())


def test_full_grade():
    if not run.OUT.is_file():
        pytest.skip("Awaiting forces")
    doc = run.study.read(run.OUT)
    args = type(
        "Args",
        (),
        dict(
            mode="check",
            level=run.old.LEVEL,
            plan=doc["picks"],
            source={
                k: doc[k]
                for k in (
                    "version",
                    "rules",
                    "plan",
                    "picks",
                    "reference",
                    "library",
                    "runner",
                    "analysis",
                )
            },
        ),
    )
    panel, choices = run.vote.locked(args.plan)
    info, _ = run.geometry(panel, choices)
    run.archive(args, info)
    args.level = "unregistered"
    with pytest.raises(ValueError, match="reassigned"):
        run.archive(args, info)
