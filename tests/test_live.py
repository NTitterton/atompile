"""Exercise the live policy interfaces against a deterministic miniature domain."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from nanollm.synthesis import environment, space

live = pytest.importorskip("nanollm.live", exc_type=ModuleNotFoundError)
REQUEST = json.loads(Path("examples/briefs/assembly.json").read_bytes())
REVERSE = json.loads(Path("examples/briefs/assembly-s16-s8.json").read_bytes())
LEFT = ("001", "102", "204", "303", "404")
RIGHT = ("000", "100", "204", "303", "404")


class Fixture:
    """Include an actual gap in the edit alphabet to test index-to-code mapping."""

    def __init__(self):
        self.calls = []

    def choices(self, pair):
        cuts = tuple([0, 1, 2, *range(20, 61)])
        return (
            cuts,
            cuts,
            tuple(range(9)),
            tuple(range(7)),
            tuple(range(int(pair.split("-")[1][1:]))),
        )

    def measure(self, job):
        self.calls.append(job)
        _, move, case, _, _ = job
        utility = 0.01 * move[0] - 0.1 * ("start" in case)
        return dict(status="unseated", utility=utility, admissible=False)


class Direct(environment.AssemblyDuel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs, domain=Fixture())

    def close(self):
        pass


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(live, "PortableDuel", Direct)
    return live.LiveDuel


def test_original_fitting_game_parity_and_repeat_savings():
    pytest.importorskip("torch")
    from nanollm.synthesis.matches import Arena

    game = Direct(rounds=3, workers=1)
    game.reset(REQUEST, seed=1900)
    choices = game._domain.choices("S8-S16")
    domain = Fixture()
    with ThreadPoolExecutor(1) as pool:
        reference = Arena(domain, game._recipe, pool)
        expected = []
        for j, moves in enumerate(((LEFT, RIGHT), (RIGHT, LEFT), (LEFT, LEFT))):
            game.step(*moves)
            ids = [environment.decode(tokens, choices) for tokens in moves]
            expected.extend(
                reference.evaluate("play", [space.Request.read(REQUEST)], [0], [ids], epoch=j)
            )
    assert game._domain.calls[1:] == domain.calls
    assert len(domain.calls) == 15
    for trial, want in zip(game.audit()["episodes"], expected, strict=True):
        assert {k: trial[k] for k in want} == want
        assert trial["returns"][0] == -trial["returns"][1]


def test_standard_interfaces(local):
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import parallel_api_test, parallel_seed_test

    def build():
        return local([REQUEST, REVERSE], rounds=3, workers=1)

    parallel_api_test(build(), num_cycles=6)
    parallel_seed_test(build)
    check_env(build().against(), skip_render_check=True)


def test_five_fields_and_private_history(local):
    with local([REQUEST, REVERSE], rounds=2) as game:
        views, info = game.reset(seed=1900, options={"index": 0})
        initial = views["left"]
        assert live.rl.text(initial).startswith("Design a diamondoid")
        assert info == {"left": {"index": 0}, "right": {"index": 0}}
        assert initial["codes"][0, 3] == 20
        assert initial["codes"][4, 15] == 415
        assert initial["action_mask"].sum() == 120
        assert np.all(initial["programs"] == -1)
        x = live.action_for(initial, LEFT)
        y = live.action_for(initial, RIGHT)
        assert live.program(initial, x) == LEFT
        for bad in (
            [0, 0],
            [-1, 0, 0, 0, 0],
            [44, 1, 2, 3, 1],
            [False, 0, 0, 1, 2],
            [0.5, 0, 0, 0, 0],
        ):
            with pytest.raises(ValueError):
                game.step({"left": x, "right": bad})
            with pytest.raises(ValueError):
                live.program(initial, bad)
        for invalid in (["003", *RIGHT[1:]], ["0", *RIGHT[1:]], list(reversed(LEFT)), LEFT[:-1]):
            with pytest.raises(ValueError):
                live.action_for(initial, invalid)
        with pytest.raises(ValueError):
            game.step({"left": x})
        assert len(game._game._domain.calls) == 1
        # Returned arrays do not define actual legal actions.
        initial["codes"][:] = 0
        initial["action_mask"][:] = 0
        assert views["right"]["codes"][4, 15] == 415
        new, r, end, cut, info = game.step({"left": x, "right": y})
        assert r["left"] == -r["right"] > 0
        assert not any(end.values()) and not any(cut.values())
        assert info["left"]["codes"] == LEFT and info["right"]["codes"] == RIGHT
        for player, tokens in (("left", LEFT), ("right", RIGHT)):
            v = new[player]
            assert game.observation_space(player).contains(v)
            assert list(v["programs"][0]) == list(map(int, tokens))
            assert np.all(v["programs"][1] == -1)
            assert v["remaining"] == 1 and not v["tests"][0, :, 1].any()
            assert v["scores"][0, 0] == pytest.approx(r[player])
            assert np.all(v["tests"][0, :, 2:] == -1)
        with pytest.raises(RuntimeError):
            game.audit()
        obs, scores, end, cut, info = game.step({"left": x, "right": x})
        assert all(end.values()) and not any(cut.values())
        assert scores == dict(left=0, right=0) and not game.agents
        assert obs["left"]["remaining"] == 0 and not obs["right"]["action_mask"].any()
        with pytest.raises(RuntimeError):
            game.step({"left": x, "right": x})
        audit = game.audit()
        audit["episodes"].clear()
        assert len(game.audit()["episodes"]) == 2
        other, _ = game.reset(seed=1900, options={"index": 1})
        assert other["left"]["action_mask"].sum() == 112
        for _ in range(20):
            z = game.action_space("left").sample()
            assert z[-1] < 8
        with pytest.raises(ValueError):
            game.step({"left": [1, 2, 3, 4, 8], "right": x})
        with pytest.raises(ValueError):
            game.reset(options={"index": True})


def test_one_side_only_and_rival_masks(local):
    calls = []

    def opponent(view, rng):
        calls.append(view)
        return live.action_for(view, RIGHT)

    env = local([REQUEST, REVERSE], rounds=2).against(opponent)
    v, _ = env.reset(seed=55, options={"index": 1, "disturbance_seed": 45})
    assert env.action_masks().shape == (120,) and env.action_masks().sum() == 112
    with pytest.raises(ValueError):
        env.step([1, 2, 3, 4, 15])
    assert not calls
    for _ in range(2):
        v, r, done, cut, info = env.step(live.action_for(v, LEFT))
        assert info["codes"] == LEFT and r > 0 and not cut
    assert done and len(calls) == 2
    np.testing.assert_array_equal(calls[1]["programs"][0], np.array(RIGHT, dtype=int))
    assert env.duel.audit()["settings"]["seed"] == 45
    env.close()


def test_empty_or_invalid_settings(local):
    for params in (
        {"requests": []},
        {"workers": 0},
        {"full_cycle": 1},
        {"powered": "cold"},
        {"rounds": 129},
    ):
        with pytest.raises(ValueError):
            local(**params)
