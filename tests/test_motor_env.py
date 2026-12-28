import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.rival import game, program

pytest.importorskip("gymnasium")
pytest.importorskip("pettingzoo")
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import api_test

from nanollm.rival.duel import DESIGNER, TESTER
from nanollm.workshop import motor_env as m

EXAMPLE = ["006000059000002000", "006000059007000000", "006000059000004001", "006000059004005015"]


def blocked(builds, stress):
    return [
        [
            dict(
                status="unseated",
                failures=["unseated"],
                admissible=False,
                credit=0.0,
                pitches=16,
                cold=c["cold"],
                torque_pn_nm=c["load_pn_nm"] / 2,
            )
            for c in stress.trials()
        ]
        for b in builds
    ]


def case():
    return json.loads(Path("examples/briefs/repair.json").read_text())


def test_round_gym_api(monkeypatch):
    with m.MotorRound() as e:
        monkeypatch.setattr(e, "_launch", blocked)
        check_env(e, skip_render_check=True)
        state, info = e.reset(options=dict(request=case()))
        assert state["launches"].shape == (4, 24) and state["design"].shape == (42,)
        assert "Steady torque" in info["prompt"] and "rewards" not in info
        info["readings"][0]["credit"] = 1.0
        other = e.encode(EXAMPLE)
        assert e.decode(other) == EXAMPLE and e.action_space.contains(other)
        assert other.shape == (4, 6)
        obs, pay, done, cut, res = e.step(other)
        assert pay == 0.0 and done and not cut and e.observation_space.contains(obs)
        assert res["choice"] == 0 and res["retained"] == info["machine"]
        assert res["advantage"] == [0.0] * 4 and res["diagnosis"] == 1
        with pytest.raises(ResetNeeded):
            e.step(other)


@pytest.mark.parametrize("bad", [False, 0, 5, "2", 2.0])
def test_worker_count(bad):
    with pytest.raises(ValueError):
        m.MotorRound(workers=bad)


def test_reject_invalid_slates(monkeypatch):
    with m.MotorRound() as e:
        monkeypatch.setattr(e, "_launch", blocked)
        with pytest.raises(ValueError):
            e.reset(options={"scope": "validation"})
        e.reset(seed=172)
        k = e.encode(EXAMPLE)
        for wrong in (k[1], k[:, ::-1] + 90, k.astype(float), k.astype(bool), k.T, k[:3]):
            with pytest.raises(ValueError):
                e.step(wrong)
        with pytest.raises(ValueError):
            e.encode(EXAMPLE[:2])
        with pytest.raises(ValueError):
            e.encode(["006009000000000123"] * 4)
        assert e.step(k)[2]


def test_duel_api(monkeypatch):
    d = m.MotorDuel(render_mode="ansi")
    monkeypatch.setattr(d.bench, "_launch", blocked)
    try:
        api_test(d, num_cycles=4, verbose_progress=False)
        d.reset(seed=74, options=dict(opening=3))
        assert d.agent_selection == TESTER
        assert d.observe(TESTER).shape == (266,)
        assert d.observe(DESIGNER).shape == (138,) and not d.observe(DESIGNER).any()
        assert "Choose one" in d.render()
        with pytest.raises(ValueError):
            d.step(-2)
        d.step(15)
        assert d.agent_selection == DESIGNER and d.render() == d.infos[DESIGNER]["prompt"]
        assert d.infos[DESIGNER]["installation"] == d.infos[TESTER]["offers"][15]
        d.step(d.bench.encode(EXAMPLE))
        assert all(d.terminations.values()) and d.rewards[TESTER] == -d.rewards[DESIGNER]
        assert "Retained" in d.render()
        d.step(None)
        d.step(None)
        assert d.agents == []
    finally:
        d.close()


def test_training_schedule():
    d = m.MotorDuel()
    try:
        parent = game.openings()[0].program
        d.reset(options=dict(round=0, lane=6))
        cfg = m.motor.settings()["search"]
        assert d.infos[TESTER]["parent"] == parent
        assert d.infos[TESTER]["offers"] == [
            s.vector for s in game.draw(cfg["seed"], 0, 0, 6, count=32)
        ]
        d.reset(options=dict(round=4, lane=11, parent=parent))
        d.reset(seed=558, options={"parent": parent})
        offers = d.infos[TESTER]["offers"]
        d.reset(seed=558, options={"parent": parent})
        assert d.infos[TESTER]["offers"] == offers
        for opts in (
            dict(round=1, lane=2),
            dict(round=24, lane=0),
            dict(round=0, lane=12),
            dict(lane=0),
            dict(round=True, lane=0),
            dict(opening=0, parent=parent),
            dict(round=0, lane=0, parent=game.openings()[1].program),
        ):
            with pytest.raises(ValueError):
                d.reset(options=opts)
    finally:
        d.close()


def usable(v):
    return [
        dict(
            status="completed",
            failures=[],
            admissible=True,
            credit=v,
            ratio_fraction=1.0,
            throughput=1.0,
            late_throughput=0.98,
            peak_reaction_nn=2.0,
            min_r_over_sigma=0.82,
            peak_phase_teeth=0.1,
        )
        for _ in range(4)
    ]


def test_mean_reward_and_retained_score_are_distinct():
    b = game.openings()[0]
    s = game.draw(72, count=1)[0]
    actions = [program.Edit.parse(w) for w in EXAMPLE]
    builds = [a.apply(b) for a in actions]
    replies = [usable(v) for v in [0.1, 0.8, 0.8, 0.3]]
    info = m.outcome(b, s, usable(0.4), actions, builds, replies)
    assert info["choice"] == 2 and info["retained"] == builds[1].program
    assert info["payoff"] == pytest.approx(0.55)
    assert info["advantage"][0] == pytest.approx(0.1 - (0.8 + 0.8 + 0.3) / 3)
    assert info["summary"][2]["grade"] == pytest.approx(0.8)
    earlier = m.outcome(b, s, usable(0.8), actions, builds, replies)
    assert earlier["choice"] == 0 and earlier["rewards"] == info["rewards"]


def test_undefined_ratio_has_finite_observations():
    b = game.openings()[0]
    s = game.draw(21, count=1)[0]
    z = usable(0.1)
    z[3].update(
        throughput=None, ratio_fraction=None, credit=0.0, admissible=False, failures=["ratio"]
    )
    x = m.view(b, s, z)
    assert np.isfinite(x["launches"]).all() and x["launches"][3, -2] == -3.0
