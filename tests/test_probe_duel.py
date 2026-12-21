"""A policy gets five private observations, then it must commit to one of its own moves."""

import numpy as np
import pytest

from nanollm.gears import probe_game as pg
from nanollm.gears import turn_arrays as ta
from nanollm.gears.turn_exam import questions

env = pytest.importorskip("nanollm.probe_env", exc_type=ModuleNotFoundError)


def task(role="play", n=4, states=True):
    rows = tuple(dict(q, cohort=role) for q in questions()[:n])
    rng = np.random.default_rng(287)
    short = rng.random((n, ta.N, pg.TRIALS))
    short[short < 0.25] = 0
    table = dict(delivery=short, passed=short > 0, league=rng.uniform(-1, 1, (n, ta.N)))
    hidden = rng.integers(-2, 3, (n, ta.WIDTH)).astype("f4") if states else None
    x = pg.Inputs.make(rows, table, hidden)
    terminal = rng.random((n, ta.N, 4))
    terminal[:, 2] = 0.6
    terminal[:, 9] = 0.0
    return x, ta.Game(rows, terminal, terminal > 0)


def test_interfaces_and_seed():
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import parallel_api_test, parallel_seed_test

    from nanollm import rl

    x, y = task()

    def create():
        return env.ProbeDuel(x, y)

    parallel_api_test(create(), num_cycles=48)
    parallel_seed_test(create)
    check_env(rl.Against(create()), skip_render_check=True)


@pytest.mark.parametrize("states", [False, True])
def test_probes_are_private_and_untried_codes_hidden(states):
    x, y = task(states=states)
    duel = env.ProbeDuel(x, y)
    start, info = duel.reset(options=dict(index=1))
    assert info["left"] == info["right"] == {"request_id": x.questions[1]["id"]}
    assert not start["left"]["readings"].any()
    assert ("hidden" in start["left"]) == states
    left = [2, 3, 4, 5, 6]
    right = [8, 9, 10, 11, 12]
    for step, (a, b) in enumerate(zip(left, right, strict=True), 1):
        result, rwd, done, cut, info = duel.step(dict(left=a, right=b))
        assert set(rwd.values()) == {0.0} and not any(done.values()) and not any(cut.values())
        for p, seq in [("left", left), ("right", right)]:
            view = result[p]
            assert duel.observation_space(p).contains(view)
            assert set(info[p]) == {"request_id", "code"}
            assert info[p]["code"] == ta.CODES[seq[step - 1]]
            assert view["remaining"] == 5 - step
            assert view["attempts"].tolist() == seq[:step] + [-1] * (5 - step)
            np.testing.assert_array_equal(view["readings"][:step], x.signals[1, seq[:step]])
            assert not view["readings"][step:].any()
            legal = set(np.flatnonzero(view["action_mask"]))
            assert legal == (set(seq) if step == 5 else set(range(ta.N)) - set(seq[:step]))
            assert duel.action_space(p).sample() in legal
            for v in view.values():
                if isinstance(v, np.ndarray):
                    v.fill(0)
        if step < 5:
            with pytest.raises(ValueError):
                duel.step(dict(left=a + 1, right=b))
    with pytest.raises(ValueError):
        duel.step(dict(left=9, right=9))
    end, rewards, done, cut, info = duel.step(dict(left=2, right=9))
    assert rewards["left"] == pytest.approx(0.8) and rewards["left"] == -rewards["right"]
    assert info["left"]["probes"] == [ta.CODES[i] for i in left]
    assert info["right"]["probes"] == [ta.CODES[i] for i in right]
    assert info["left"]["delivery"] == [0.6] * 4
    assert all(done.values()) and not any(cut.values())
    assert all(
        duel.observation_space(p).contains(view) and not view["readings"].any()
        for p, view in end.items()
    )
    with pytest.raises(RuntimeError):
        duel.step(dict(left=2, right=9))


def test_partitions_and_action_masks():
    x, game = task()
    assert len(x.identity()["order"]) == 64
    assert len(x) == len(game)
    with pytest.raises(ValueError):
        env.ProbeDuel(*task("test"))
    with pytest.raises(ValueError):
        env.ProbeDuel(*task("validation"))
    with pytest.raises(ValueError):
        env.ProbeDuel(x, ta.Game(game.questions[::-1], game.delivery, game.passed))
    with pytest.raises(ValueError):
        env.ProbeDuel.from_machines("no-files")
    for hist in [[0, 0], [1, 2, -1], [75], [2, True], list(range(6))]:
        with pytest.raises(ValueError):
            pg.mask(hist)
