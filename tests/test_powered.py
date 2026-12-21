import math
from copy import deepcopy
from pathlib import Path

import pytest

from nanollm.library import motor_score as score
from nanollm.library import physical
from nanollm.library import powered as lab
from nanollm.synthesis import space
from nanollm.transmission import coupled


def settings():
    return lab.read(lab.PLAN), lab.read(physical.PLAN), lab.read(physical.PREVIOUS)


def test_joint_windows_have_no_leakage_and_half_steps_keep_the_stresses():
    plan, cfg, prior = settings()
    groups = {r: lab.windows(r, plan, cfg, prior) for r in lab.SIZES}
    assert {r: len(v) for r, v in groups.items()} == lab.SIZES
    windows = [r.window for role in (*lab.TRAIN, "test") for _, r in groups[role]]
    assert len(set(windows)) == len(windows)
    assert groups["refine"] == groups["test"][::4]
    for role, group in groups.items():
        for i, q in group:
            m = lab.assignments(role, plan, cfg, q, i)
            if role in lab.TEST:
                assert m["conditions"] == space.stresses(cfg, q, "test", i)
                assert m["pitches"] == math.lcm(*(int(s[1:]) for s in q.window.pair.split("-")))
                assert m["dt"] == (0.01 if role == "test" else 0.005)
            else:
                assert len(m["conditions"]) == (4 if role == "validation" else 2)
                assert m["conditions"][0] == {}
            cold = m["conditions"][-1]
            assert cold["cold"] and cold["load_pn_nm"] == -q.load
            for case in m["conditions"]:
                motor = lab.motor(q, case, m["dt"])
                assert motor.start < int(q.window.pair.split("-")[0][1:])
                if case:
                    assert motor.start % 2 == int(role in lab.TEST)


def test_missing_engagement_and_support_changes():
    q = lab.windows("supervision", *settings())[0][1]
    r = dict(
        status="completed",
        peak_reaction_nn=7.0,
        delivery_fraction=0.8,
        work_vs_ideal=0.9,
        peak_phase_teeth=0.06,
        failures=["support"],
        late_throughput=0.9,
        steps=100,
        requested_steps=100,
    )
    assert score.grade(dict(status="unseated"), q)["utility"] == -1
    fail = score.grade(r, q)
    assert fail["accurate"] and not fail["admissible"] and fail["credit"] == 0
    assert fail["utility"] == pytest.approx(-0.525)
    for goal, value in [("delivery", 0.8), ("tracking", 0.8), ("reaction", 0.3)]:
        passed = score.grade(r, space.Request(q.window, 10, goal))
        assert passed["admissible"] and passed["credit"] == 0.9
        assert passed["utility"] == pytest.approx(0.5 + 0.25 * (0.9 + value))
    r["failures"].append("ratio")
    assert not score.grade(r, space.Request(q.window, 10, "reaction"))["admissible"]


@pytest.fixture(scope="module")
def domain():
    if not (Path("artifacts/atompile/reference.parquet").exists() and coupled.LIBRARY.exists()):
        pytest.skip("Build the reference parts and coupled kernel")
    return space.Domain()


@pytest.mark.parametrize("pair", ["S8-S8", "S8-S16", "S16-S16", "S16-S8"])
def test_coupled_accounting_for_all_speed_ratios(pair, domain):
    plan, cfg, _ = settings()
    q = space.Request(space.Window(pair, space.lower(pair) + 2.75, 0, 900, 50), 8, "delivery")
    spec = lab.assignments("test", plan, cfg, q, 0)
    spec["pitches"] = 1
    move = list(space.CENTER)
    gears, mount = domain.build(q.window, move)
    cases = spec["conditions"]
    for case in [cases[0], cases[-1]]:
        outcome = lab.measure(gears, mount, q, case, spec, plan)
        row = score.diagnostics(outcome, spec, q, move, case, plan)
        result = score.grade(outcome, q)
        assert row["admissible"] == result["admissible"]
        assert row["credit"] == result["credit"]
        altered = dict(outcome, torque_pn_nm=outcome["torque_pn_nm"] * 1.01)
        with pytest.raises(ValueError, match="torque accounting"):
            score.diagnostics(altered, spec, q, move, case, plan)
        if outcome["status"] != "unseated":
            altered = dict(outcome, load_work_ev=outcome["load_work_ev"] + 0.1)
            with pytest.raises(ValueError):
                score.diagnostics(altered, spec, q, move, case, plan)


def test_cross_platform_teacher_replay_if_present():
    path = lab.ROOT / "supervision/window-0000.json"
    if not path.exists():
        pytest.skip("Needs the real training trial")
    plan, _, prior = settings()
    raw = lab.read(path)["block"]
    dims = score.dimensions()
    q = score.checked(raw, plan, dims)
    options = list(score.targets(raw, "supervision", prior))
    assert len(options) == 6 and all(len(v) == 16 for _, v in options)
    assert len({req for req, v in options}) == 6 and q in dict(options)
    assert all(-1 <= x <= 1 for _, v in options for x in v)
    changed = deepcopy(raw)
    changed["trials"][1][0]["driver_inertia_ev_ps2"] *= 1.01
    with pytest.raises(ValueError):
        score.checked(changed, plan, dims)


def test_prediction_seal_keeps_the_same_program_menu():
    import numpy as np

    from nanollm.library import motor_rank

    class Small:
        choices = space.Domain.choices
        cuts = tuple(range(16))

    plan, cfg, prior = settings()
    suite = lab.windows("test", plan, cfg, prior)
    values = {q: [float(i == 7) for i in range(16)] for _, q in suite if q.window.pair != "S16-S8"}
    fixed = motor_rank.fixed(values)
    assert set(fixed) == set(prior["training_pairs"] + prior["transfer_pairs"])
    assert set(fixed.values()) == {7}
    q = suite[-1][1]
    pair = q.window.pair
    archive = {
        pair: [None]
        + [
            dict(edits=[k, 0], span=q.window.span, axial=q.window.axial, registration=0)
            for k in range(1, 16)
        ]
    }
    menus = Small().choices(pair)
    uniform = [np.full(len(g), -np.log(len(g))).tolist() for g in menus]
    changed = deepcopy(uniform)
    changed[0] = np.log([0.01] * 15 + [0.85]).tolist()
    profiles = [dict(supervised=uniform, self_play=changed)]
    programs = physical.programs(q.window, archive)
    control = dict(
        index=0, request=q.record(), programs=programs, actions=dict(recommended=12, restricted=2)
    )
    (item,) = motor_rank.decisions(Small(), [q], archive, profiles, [control], fixed, "self_play")
    assert item["actions"] == dict(
        supervised=0, self_play=15, powered=15, prescribed=12, restricted=2, fixed=7, center=0
    )
    control["programs"][1] = control["programs"][2]
    with pytest.raises(ValueError, match="menus"):
        motor_rank.decisions(Small(), [q], archive, profiles, [control], fixed, "self_play")


def test_physical_forecasts_cannot_be_generated_by_opening_the_test(tmp_path):
    assert lab.certificates(tmp_path, "play") is None
    with pytest.raises(FileNotFoundError):
        lab.certificates(tmp_path, "test")
    with pytest.raises(FileNotFoundError):
        lab.certificates(tmp_path, "refine")
