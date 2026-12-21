import json
from pathlib import Path

import numpy as np
import pytest

from nanollm import guided
from nanollm.synthesis import design


def setup():
    def load(path):
        return json.loads(Path(path).read_bytes())

    plan = load("configs/guided.json")
    requests = [design.validate(load(f"examples/briefs/{k}.json")) for k in plan["models"]]
    return plan, requests


def test_fixed_calls_on_each_prior():
    plan, requests = setup()
    cfg = guided.settings(plan)
    menus = [tuple(range(n)) for n in (44, 44, 9, 7, 16)]
    flat = [np.full(len(m), 1 / len(m)) for m in menus]
    biased = [(np.arange(len(m)) + 1) / sum(range(1, len(m) + 1)) for m in menus]
    initial = {k: flat if k.startswith("uniform") else biased for k in guided.ARMS}
    calls = []

    def evaluate(stage, rnd, draws):
        calls.append((stage, rnd, draws))
        return {p: float(sum(p)) for moves in draws.values() for p in moves}

    result = guided.optimizer(cfg, requests[0], menus, initial, 347, evaluate)
    assert guided.optimizer(cfg, requests[0], menus, initial, 347, evaluate) == result
    assert len(calls) == 10
    _, _, first = calls[0]
    assert first["model"] == first["model_adapt"]
    assert first["uniform"] == first["uniform_adapt"]
    for name in guided.ARMS:
        selected = result["selected"][name]
        observed = [move for _, _, draws in calls[:4] for move in draws[name]]
        assert len(observed) == len(set(observed)) == 32
        assert len(calls[4][2][name]) == 3
        assert selected["score"] == max(map(sum, observed))
        assert tuple(selected["program"]) in observed
        curve = [entry[name]["best"] for entry in result["rounds"]]
        assert curve == sorted(curve)
    after = calls[1][2]
    assert after["model"] != after["model_adapt"]
    assert after["uniform"] != after["uniform_adapt"]
    # Deploying an arm by itself must yield exactly the same draws as in the study.
    for name in guided.ARMS:
        solo = guided.optimizer(cfg, requests[0], menus, {name: initial[name]}, 347, evaluate)
        assert solo["selected"] == {name: result["selected"][name]}
        assert solo["rounds"] == [{name: r[name]} for r in result["rounds"]]
        assert all(set(draws) == {name} for _, _, draws in calls[-5:])
    with pytest.raises(ValueError, match="strategy"):
        guided.optimizer(cfg, requests[0], menus, {}, 347, evaluate)


def test_perturbations_are_paired_and_well_formed():
    plan, requests = setup()
    assert {r.window.pair for r in requests} == {"S8-S8", "S8-S16", "S16-S8", "S16-S16"}
    for r in requests:
        for stage, n in zip(("screen", "refine", "test"), (3, 5, 13), strict=True):
            suite = guided.scenario(plan, r, stage)
            assert suite == guided.scenario(plan, r, stage)
            assert len(suite["trials"]) == n
            for case, kind in zip(suite["trials"], suite["kinds"], strict=True):
                assert case["start"] % 2 == (stage == "test")
                assert abs(case.get("span_delta", 0)) <= 0.25
                assert abs(case.get("axial_delta", 0)) <= 0.9
                if kind == "reverse":
                    assert case["cold"] and case["load_pn_nm"] == -r.load
                if kind == "faster":
                    assert case["pitch_ps"] == 37.5 and case["load_pn_nm"] == 1260
            if stage == "test":
                assert suite["pitches"] == (8 if r.window.pair == "S8-S8" else 16)
    plan["sampling"]["keep"] = 6
    with pytest.raises(ValueError, match="Invalid"):
        guided.settings(plan)


def test_failed_programs_score_zero_delivery():
    bad = dict(status="unseated", admissible=False, accurate=False, utility=-1.0)
    good = dict(
        status="completed",
        admissible=True,
        accurate=True,
        utility=0.7,
        positive_work_ev=10,
        delta_energy_ev=0.5,
        load_work_ev=8,
        delivery_fraction=0.8,
    )
    score = guided.metrics([good, bad, bad, good])
    assert score["delivered"] == pytest.approx(0.4)
    assert score["passed"] == score["finished"] == 0.5
    assert score["utility"] == pytest.approx(0.25 * 0.7 + 0.25 * (-0.15) - 0.5)
    with pytest.raises(ValueError, match="distinct"):
        guided.propose([[1]], [[1.0]], {}, 2, "bad")
