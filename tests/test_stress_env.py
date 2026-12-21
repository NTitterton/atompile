"""Exercise both RL actor orders and the fixed, cross-platform training arrays."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import machine_turns as machines
from nanollm.gears import turn_arrays as ta


def test_game_matches_signed_science_arrays():
    proof = json.loads(Path("reports/full-short.json").read_bytes())
    assert proof["machines"] == machines.MACHINES
    for role, pair in machines.PINS.items():
        cols = proof["roles"][role]["short"]["columns"]
        assert pair == (cols["delivery"], cols["passed"])
    for role in ("test", "validation", "holdout"):
        with pytest.raises(ValueError, match="fitting"):
            machines.game("", role=role)


@pytest.mark.parametrize("role", ["train", "play"])
def test_recover_public_games_without_native_build(monkeypatch, role):
    path = Path("artifacts/snapshots/v1/machines")
    if not (path / "manifest.json").exists():
        pytest.skip("Optional Machines snapshot")
    files = []
    reader = machines.referenced

    def capture(root, entries, name):
        files.append(name)
        return reader(root, entries, name)

    monkeypatch.setattr(machines, "referenced", capture)
    g = machines.game(path, role=role)
    assert len(g) == 4800
    assert g.passed.sum() == {"train": 5319609, "play": 5288035}[role]
    assert len(files) == len(set(files)) == 16
    assert all(
        f.startswith("data/gear_moving/train/") or f == f"data/design/{role}/drive.parquet"
        for f in files
    )
    assert all(
        q["cohort"] == role and set(q) == {"id", "prompt", "mesh", "cohort"} for q in g.questions
    )


@pytest.fixture
def s():
    return pytest.importorskip("nanollm.stress_env", exc_type=ModuleNotFoundError)


@pytest.mark.filterwarnings("ignore:Agents have different .*")
@pytest.mark.filterwarnings("ignore:Observation numpy array is all zeros")
@pytest.mark.filterwarnings("ignore:We recommend agents to be named")
@pytest.mark.filterwarnings("ignore:Environment has not defined a render")
def test_standard_aec_and_gym(s):
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import api_test, seed_test
    from test_turn_duel import fixture

    def game():
        return s.StressTest(fixture())

    api_test(game(), num_cycles=40)
    seed_test(game)
    for role in (s.DESIGNER, s.TESTER):
        check_env(s.Against(game(), role=role), skip_render_check=True)


@pytest.mark.parametrize("size", [4, 36])
def test_visibility_masks_and_accounting(s, size):
    from test_turn_duel import fixture

    from nanollm.rl import text

    g = fixture(size)
    q = g.questions[2]
    h = np.full((len(g), ta.WIDTH), 0.5, dtype=np.float32)
    env = s.StressTest(g, hidden=h)
    with pytest.raises(RuntimeError):
        env.step(2)
    env.reset(seed=318, options={"index": 2})
    assert env.agent_selection == "designer"
    left, reward, done, trunc, info = env.last()
    assert info == dict(request_id=q["id"]) and reward == 0 and not done and not trunc
    assert text(left) == q["prompt"] and left["action_mask"].all()
    assert env.observation_space("designer").contains(left)
    assert not env.observe("tester")["action_mask"].any()
    assert not env.observe("tester")["proposal"].any()
    chosen = 12
    move = left["moves"][chosen].copy()
    left["hidden"].fill(0)
    left["moves"].fill(0)
    assert (h == 0.5).all()
    for invalid in (False, True, np.bool_(True), -1, 75, 2.0):
        with pytest.raises(ValueError):
            env.step(invalid)
        assert env.agent_selection == "designer"
    env.step(np.int32(chosen))
    assert env.agent_selection == "tester"
    right, reward, done, trunc, info = env.last()
    assert info == dict(request_id=q["id"]) and reward == 0 and not done and not trunc
    assert env.observation_space("tester").contains(right)
    assert right["action_mask"].shape == (size,) and right["action_mask"].all()
    assert {"hidden", "moves", "reward", "reference"}.isdisjoint(right)
    np.testing.assert_array_equal(right["proposal"], move)
    assert ta.CODES[chosen] in text(right)
    for invalid in (False, -1, size, None):
        with pytest.raises(ValueError):
            env.step(invalid)
    env.step(0)
    x = env.infos["designer"]
    assert x["code"] == ta.CODES[chosen] and x["condition"] == 0
    ref = x["reference"]
    d = float(g.delivery[2, chosen, ref])
    assert x["delivery"] == (d, 0.0) and x["passed"] == (d > 0, False)
    assert env.rewards == {"designer": d / 2, "tester": d}
    assert d > 0
    with pytest.raises(ValueError):
        env.step(1)
    for who, value in (("designer", d / 2), ("tester", d)):
        assert env.agent_selection == who
        final, reward, done, trunc, record = env.last()
        assert not final["action_mask"].any() and text(final) == ""
        assert reward == value and done and not trunc and record == x
        env.step(None)
    assert not env.agents
    env.reset(seed=318, options={"index": 2})
    env.step(12)
    env.step(ref)
    assert env.infos["designer"]["reference"] == ref
    assert env.rewards == dict(designer=d, tester=0.0)
    with pytest.raises(ValueError, match="fitting"):
        s.StressTest(
            ta.Game(tuple(dict(q, cohort="test") for q in g.questions), g.delivery, g.passed)
        )
    with pytest.raises(ValueError, match="fitting"):
        s.StressTest.open("", sha256="0" * 64, role="validation")


def test_challenge_indices(s):
    assert [s.condition(4, i)["case"] for i in range(4)] == list(ta.CASES)
    for i in range(36):
        dx, dy, e, t = machines.k.OFFSETS[:, i]
        assert s.condition(36, i) == dict(
            span_steps=dx, axial_angstrom=dy, overload=bool(e), alternate_speed=bool(t)
        )
        assert i == 12 * (dx + 1) + 4 * (dy + 1) + 2 * e + t
    for size, i in ((4, 4), (36, True), (5, 1)):
        with pytest.raises(ValueError):
            s.condition(size, i)


def test_gym_roles_are_compatible(s):
    from test_turn_duel import fixture

    from nanollm.gears import turn_models

    designer = turn_models.load("short-conditional")
    left = s.Against(s.StressTest(fixture(36)), role="designer", opponent=lambda obs, rng: 3)
    right = s.Against(
        s.StressTest(fixture(36)), role="tester", opponent=lambda obs, rng: designer.act(obs)
    )
    start, _ = left.reset(seed=44)
    choice = designer.act(start)
    response, _ = right.reset(seed=44)
    np.testing.assert_array_equal(response["proposal"], start["moves"][choice])
    _, a, _, _, x = left.step(choice)
    _, b, _, _, y = right.step(3)
    assert x == y
    c, d = x["delivery"]
    assert a == (c + d) / 2 and b == c - d
    with pytest.raises(RuntimeError):
        left.step(0)
