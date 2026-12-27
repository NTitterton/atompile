"""CPU mechanisms for live repair, using fixed inputs for API and replay tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.rival import bench, game, program, session

DEMO = Path("examples/briefs/repair.json")
MOVES = ("005000059005007000", "000000059003003000")


def blocked(*args):
    return [
        dict(
            status="unseated",
            steps=0,
            reason="test",
            admissible=False,
            utility=-1.0,
            accurate=False,
            failed=["unseated"],
            credit=0.0,
        )
        for _ in range(4)
    ]


def fixture():
    return json.loads(DEMO.read_bytes())


def test_convert_physical_units():
    doc = fixture()
    b, s = bench.request(doc)
    assert bench.brief(b, s) == doc
    assert b.program == [0, 0, 82.35, 0.0, 0]
    assert s.start == 3
    for direction in [-1, 1]:
        inputs = doc["installation"]
        inputs.update(
            load_pn_nm=925 + direction * 275,
            pitch_ps=42 + direction * 10,
            sigma_multiplier=1 + direction * 0.01,
            span_error_angstrom=0.23 * direction,
            axial_error_angstrom=0.92 * direction,
        )
        _, stress = bench.request(doc)
        assert np.allclose(stress.vector[1:], direction)
    for key, v in (
        ("start", True),
        ("load_pn_nm", -10),
        ("pitch_ps", np.nan),
        ("axial_error_angstrom", 0.921),
        ("extra", 1),
    ):
        bad = copy.deepcopy(doc)
        bad["installation"][key] = v
        with pytest.raises(ValueError):
            bench.request(bad)


def test_step_resume_and_no_seated_pose(tmp_path):
    b, s = bench.request(fixture())
    h = bench.experiment(blocked, b, s, [MOVES[0]])
    assert h.choice == 0
    assert h.current[0].program == [0, 59, 81.85, -3.0, 0]
    assert h.observation().startswith("Repair")
    data = h.record()
    out = tmp_path / "first"
    note = bench.write(out, h)
    assert all(v is None for v in note["starts"].values())
    with np.load(out / "driver.npz", allow_pickle=False) as f:
        assert len(f["atomic_numbers"]) == 4518
    with pytest.raises(FileExistsError):
        bench.write(out, h)
    last = bench.experiment(blocked, b, s, [MOVES[1]], previous=data)
    assert last.finished and last.choice == 0
    assert last.current[0].program == [0, 59, 81.6, -3.75, 0]
    assert bench.check_winner(last, blocked)["candidate"] == 0
    with pytest.raises(ValueError, match="ongoing"):
        bench.experiment(blocked, game.openings()[1], s, [], previous=data)
    data["candidates"][-1]["changed"] = False
    with pytest.raises(ValueError, match="Different stress"):
        session.Session.replay(data)


def test_hold_consumes_attempt():
    b, s = bench.request(fixture())
    h = session.Session(s, b, blocked())
    hold = "001" + "000" * 5
    h.append(hold, simulate=lambda *a: pytest.fail("Unchanged build"))
    assert h.attempts == 1 and h.best == h.current
    with pytest.raises(ValueError, match="same readings"):
        h.append(hold, records=[])
    with pytest.raises(ValueError, match="six contiguous"):
        h.append("000", simulate=blocked)
    assert not h.finished


def test_gymnasium_api_and_actions(monkeypatch):
    gym = pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    from nanollm.rival.env import RepairEnv

    with RepairEnv() as env:
        monkeypatch.setattr(env, "_measure", blocked)
        check_env(env, skip_render_check=True)
        with pytest.raises(ValueError):
            env.decode(np.zeros(6))
        obs, info = env.reset(seed=5061, options={"request": fixture()})
        assert "Trial errors" in info["prompt"] and info["machine"][2] == 82.35
        assert env.observation_space.contains(obs) and obs["launches"].shape == (4, 22)
        for i, code in enumerate(MOVES):
            action = env.encode(code)
            assert env.decode(action) == code
            obs, reward, done, truncated, info = env.step(action)
            assert done == (i == 1) and not truncated and reward == 0.0
            assert info["prompt"] is None if done else info["prompt"] is not None
        assert session.Session.replay(info["session"]).finished
        with pytest.raises(gym.error.ResetNeeded):
            env.step(env.encode(MOVES[0]))


def test_two_player_step_order(monkeypatch):
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import api_test

    from nanollm.rival.duel import DESIGNER, TESTER, RepairDuel

    env = RepairDuel()
    monkeypatch.setattr(env.bench, "_measure", blocked)
    try:
        api_test(env, num_cycles=5, verbose_progress=False)
        env.reset(seed=781, options={"opening": 2})
        assert env.agent_selection == TESTER and env.observe(TESTER).shape == (266,)
        with pytest.raises(ValueError):
            env.step(True)
        offers = env.infos[TESTER]["offers"]
        env.step(17)
        assert env.infos[DESIGNER]["installation"] == offers[17]
        for move in MOVES:
            assert env.agent_selection == DESIGNER
            env.step(env.bench.encode(move))
        assert all(env.terminations.values()) and sum(env.rewards.values()) == 0
        env.step(None)
        env.step(None)
        assert not env.agents
    finally:
        env.close()


def test_command_reproduces_example():
    from nanollm.cli import parser
    from nanollm.rival.command import start

    args = parser().parse_args(["repair", "out", "--edits", *MOVES])
    b, s, edits, _, _ = start(args)
    assert edits == list(MOVES)
    assert (b, s) == bench.request(fixture())
    for x in program.domains():
        assert len(x) == len(set(x))


def test_reference_return_and_installation(monkeypatch):
    pytest.importorskip("gymnasium")
    from nanollm.rival.env import RepairEnv

    record = json.loads(Path("reports/repair-example.json").read_bytes())
    replay = session.Session.replay(record["session"])
    assert replay.choice == 2 and replay.finished
    assert replay.best[0].program == [0, 59, 81.6, -3.75, 0]
    fine = record["refinement"]
    group = game.check(replay.best[0], replay.installation, session.TEST, fine["measurements"])
    assert game.report(group) == fine["summary"] and fine["verdict_changes"] == 0
    assert fine["summary"]["passed"] == 4 and fine["summary"]["grade"] == pytest.approx(
        0.5920833187900769
    )
    candidates = iter(replay.entries())

    def repeat(build, stress, mode):
        v = next(candidates)
        assert (
            v["build"] == build.program and stress == replay.installation and mode == session.MODE
        )
        return v["measurements"]

    with RepairEnv() as env:
        monkeypatch.setattr(env, "_measure", repeat)
        _, info = env.reset(options={"request": fixture()})
        assert info["summary"]["passed"] == 0
        total = 0
        for code in MOVES:
            _, reward, _, _, info = env.step(env.encode(code))
            assert info["diagnosis_correct"] and reward > 0
            total += reward
        assert total == pytest.approx(game.grade(replay.best[1]))
        assert info["session"] == record["session"]
