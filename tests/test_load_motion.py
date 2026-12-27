"""A turn must match a physical assembly in both load directions."""

import json
from dataclasses import asdict
from functools import partial

import pytest

from nanollm.rival import game
from nanollm.workshop import fixed_load, permanent
from nanollm.workshop import load_motion as lm


def fixture():
    doc = json.loads(permanent.SEAL.read_bytes())
    plan = json.loads(fixed_load.PLAN.read_bytes())
    wanted = lm.inputs(plan, doc)
    assert len(wanted) == 192
    return plan["study"], wanted


def test_same_candidates_for_all_three_moving_panels():
    study, requests = fixture()
    assert len(study["jobs"]) == 128
    for stage in lm.STAGES:
        k = next(k for k in requests if k[0].startswith(stage + "."))
        role, i, b, s = requests[k]
        entry = dict(
            id=k[0],
            candidate=k[1],
            index=i,
            build=asdict(b),
            installation=asdict(s),
            labels=[role],
            passed=3,
        )
        modes = []
        for case, t in zip(lm.CASES, s.trials(), strict=True):
            modes.append(
                dict(
                    id=k[0],
                    candidate=k[1],
                    case=case,
                    driver_cut=b.driver,
                    follower_cut=b.follower,
                    register=b.clock,
                    start=s.start,
                    span_angstrom=b.span + t["span_delta"],
                    axial_angstrom=b.axial + t["axial_delta"],
                    load_pn_nm=t["load_pn_nm"],
                    pitch_ps=t["pitch_ps"],
                    sigma_multiplier=t["scale"],
                    cold_start=t["cold"],
                    requested_pitches=game.settings()[stage]["pitches"],
                    admissible=case != "cold_reverse",
                )
            )

        read = partial(lm.outcomes, {k: requests[k]})

        assert read([entry], modes) == {(role, i, stage): ["cold_reverse"]}
        for segment in (modes[1:], modes + modes[:1]):
            with pytest.raises(ValueError):
                read([entry], segment)
        with pytest.raises(ValueError, match="deployment"):
            read([dict(entry, labels=["other"])], modes)
        for field in (
            "load_pn_nm",
            "start",
            "span_angstrom",
            "sigma_multiplier",
            "pitch_ps",
            "register",
            "cold_start",
        ):
            with pytest.raises(ValueError, match="physical"):
                read([entry], [dict(modes[0], **{field: -3})] + modes[1:])


def test_joint_count_includes_misses_on_different_stages():
    study, _ = fixture()
    states = [dict(accepted=True, failed=[]) for _ in study["jobs"]]
    misses = {
        (role, i, mode): [] for role in study["roles"] for i in range(16) for mode in lm.STAGES
    }
    states[study["calls"][2]["trained"][1]] = dict(accepted=False, failed=["free_force"])
    misses["trained", 2, "endurance"] = ["cold_reverse"]
    misses["trained", 0, "test"] = ["cold_forward"]
    misses["trained", 0, "refine"] = ["warm_forward"]
    misses["trained", 1, "refine"] = ["warm_forward"]
    counts = lm.compare(study, states, misses)
    assert counts["primary"] == dict(both=15, first_only=0, second_only=1, neither=0)
    trained = counts["counts"]["trained"]
    assert trained["held"] == 15 and trained["all_moving"] == 13
    assert trained["both"] == 13 and trained["neither"] == 1 and trained["only_stationary"] == 2
    assert trained["by_panel"] == dict(test=15, refine=14, endurance=15)
    with pytest.raises(ValueError, match="Missing"):
        lm.compare(study, states[:-1], misses)
