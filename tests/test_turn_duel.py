"""Check Full Turns data isolation, action decoding and both RL interfaces."""

import gzip
import json

import numpy as np
import pytest

from nanollm.gears import turn_arrays as ta

env = pytest.importorskip("nanollm.turn_duel", exc_type=ModuleNotFoundError)


def fixture(horizon=4):
    with gzip.open("examples/drive/cycle-questions.jsonl.gz", "rt") as f:
        # Reuse the printed language format with made-up labels, never real test feedback.
        rows = tuple(dict(json.loads(next(f)), cohort="play") for _ in range(4))
    x = np.random.default_rng(137).uniform(size=(len(rows), ta.N, horizon))
    x[:, :, 0] = 0
    x[:, 5, :] = 0.6
    x[:, 0, :] = 0
    return ta.Game(rows, x, x > 0)


def test_parallel_and_gym():
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import parallel_api_test, parallel_seed_test

    from nanollm import rl

    def build():
        return env.TurnDuel(fixture())

    parallel_api_test(build(), num_cycles=32)
    parallel_seed_test(build)
    check_env(rl.Against(build()), skip_render_check=True)


@pytest.mark.parametrize("n", [4, 36])
@pytest.mark.parametrize("expose", [False, True])
def test_inputs_and_outcomes(n, expose):
    from nanollm import rl

    game = fixture(n)
    states = np.ones((len(game), ta.WIDTH), np.float32) if expose else None
    duel = env.TurnDuel(game, hidden=states)
    with pytest.raises(RuntimeError):
        duel.step(dict(left=0, right=0))
    obs, info = duel.reset(options=dict(index=2))
    left, right = obs.values()
    q = game.questions[2]
    assert (
        left.keys()
        == right.keys()
        == {"observation", "action_mask", "remaining", "codes", "request", "moves"}
        | ({"hidden"} if expose else set())
    )
    assert info == {p: dict(request_id=q["id"]) for p in rl.PLAYERS}
    assert rl.text(left) == q["prompt"]
    assert [rl.codes(left, i)[0] for i in range(75)] == list(ta.CODES)
    assert left["request"].shape == (33,) and left["moves"].shape == (75, 8)
    assert all(duel.observation_space(a).contains(o) for a, o in obs.items())
    for k in (
        "observation",
        "action_mask",
        "codes",
        "request",
        "moves",
        *(["hidden"] if expose else []),
    ):
        assert not np.shares_memory(left[k], right[k])
        left[k].fill(0)
    for bad in ({"left": 1}, dict(left=75, right=1), dict(left=1, right=False)):
        with pytest.raises(ValueError):
            duel.step(bad)
    final, rewards, done, trunc, record = duel.step(dict(left=np.int32(5), right=0))
    assert rewards["left"] == pytest.approx(0.8) and rewards["right"] == -rewards["left"]
    assert all(done.values()) and not any(trunc.values())
    assert all(duel.observation_space(a).contains(v) for a, v in final.items())
    assert all(
        not v["action_mask"].any() and not rl.text(v) and not v["moves"].any()
        for v in final.values()
    )
    assert record["left"]["delivery"] == [0.6] * n and record["left"]["code"] == ta.CODES[5]
    assert record["right"]["passed"] == [False] * n
    assert duel.agents == []
    with pytest.raises(RuntimeError):
        duel.step(dict(left=0, right=3))
    obs, _ = duel.reset(options={"index": 2})
    assert rl.text(obs["left"]) == q["prompt"]
    assert duel.step(dict(left=5, right=5))[1] == {"left": 0, "right": 0}
    duel.close()


def test_training_splits_only(tmp_path):
    game = fixture()
    for key in ("validation", "test", "reserved", "earlier"):
        with pytest.raises(ValueError, match="fitting"):
            env.TurnDuel.open(tmp_path, sha256="0" * 64, role=key)
        with pytest.raises(ValueError, match="fitting"):
            env.TurnDuel(
                ta.Game(
                    tuple(dict(q, cohort=key) for q in game.questions), game.delivery, game.passed
                )
            )
    with pytest.raises(ValueError, match="prompt count"):
        env.TurnDuel(game, hidden=np.ones((3, ta.WIDTH), np.float32))
