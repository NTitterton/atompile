"""A proper simultaneous full-cycle game and strict separation of feedback from proposals."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile.tasks import fingerprint
from nanollm.gears import cycle_game as game


def episode(example=0):
    prompt = f"Demo {example}. Move 0 to 4."
    data = [[0.50] * 4, [0.51] * 4, [0] * 4, [0.95, 0, 0.95, 0], [0.7] * 4]
    return dict(
        id=fingerprint(prompt),
        prompt=prompt,
        proposals=[
            dict(
                code=k,
                rank=i + 1,
                logp=-2.0 - i,
                short=dict.fromkeys(game.screen.COLUMNS, i / 6),
                trials=[
                    dict(condition=k, admissible=x > 0, failed=[] if x else ["ratio"], delivery=x)
                    for k, x in zip(game.CASES, row, strict=True)
                ],
            )
            for i, (k, row) in enumerate(
                zip(("001", "412", "222", "320", "440"), data, strict=True)
            )
        ],
    )


def test_duels_are_zero_sum_and_opponent_dependent():
    x = game.delivery(episode())
    v, w = game.payoffs(x)
    assert v == pytest.approx([0.5, 0.51, 0, 0.95 * 0.375, 0.7])
    assert np.array_equal(w, -w.T)
    assert w[0, 1] == pytest.approx(-0.005)
    assert w[4, 2] == pytest.approx(0.85)
    assert w[0, 3] == pytest.approx(0.5 * (0.5 - 0.95 * 0.375) + 0.5 * 0.25)
    assert (w[1, 0] - w[2, 0]) != (w[1, 4] - w[2, 4])
    settings = json.loads(Path("configs/cycle-league.json").read_bytes())["training"]
    assert {k: settings[k] for k in game.RULE} == game.RULE
    _, m = game.payoffs(np.array([x, x]))
    assert m.shape == (2, 5, 5) and np.array_equal(m[1], w)
    for bad in [[], x[:4], np.full((5, 4), np.nan), np.full((5, 4), 1.02)]:
        with pytest.raises(ValueError, match="fractions"):
            game.payoffs(bad)


def test_player_and_referee_boundaries():
    row = episode()
    game1 = game.Competition([row])
    with pytest.raises(ValueError, match="duplicate"):
        game.Competition([row, row])
    view = game1.requests[0]
    assert set(vars(view)) == {"prompt", "id", "codes", "logp", "short"}
    assert view.codes[0] == "001"
    row["proposals"][1]["trials"][0]["delivery"] = 0.2
    game2 = game.Competition([row])
    assert view == game2.requests[0]
    assert game1.match(0, 1, 0) != game2.match(0, 1, 0)
    for invalid in [-1, True, 0.5, 5]:
        with pytest.raises(ValueError, match="index"):
            game1.match(0, invalid, 4)
    row["proposals"][2]["trials"][0]["delivery"] = 0.8
    with pytest.raises(ValueError, match="failed design"):
        game.Competition([row])
    row = episode()
    row["proposals"][2]["short"]["future"] = 0.5
    with pytest.raises(ValueError, match="only"):
        game.Competition([row])


def test_cycle_duel_interfaces():
    env = pytest.importorskip("nanollm.cycle_duel", exc_type=ModuleNotFoundError)
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import parallel_api_test, parallel_seed_test

    from nanollm import rl

    def build():
        return env.CycleDuel(game.Competition(episode(i) for i in range(3)))

    parallel_api_test(build(), num_cycles=32)
    parallel_seed_test(build)
    check_env(rl.Against(build()), skip_render_check=True)
    duel = build()
    views, info = duel.reset(options=dict(index=2))
    assert set(info["left"]) == {"request_id"}
    assert rl.text(views["left"]) == episode(2)["prompt"]
    assert rl.codes(views["right"], 0) == ("001",)
    views["left"]["short"].fill(42)
    assert views["right"]["short"].max() < 1
    with pytest.raises(ValueError, match="simultaneous"):
        duel.step({"left": 0})
    with pytest.raises(ValueError, match="index"):
        duel.step({"left": -1, "right": 1})
    obs, r, done, truncated, infos = duel.step({"left": 0, "right": 1})
    assert r == pytest.approx(dict(left=-0.005, right=0.005))
    assert all(done.values()) and not any(truncated.values())
    assert infos["left"]["utility"] == 0.5 and infos["right"]["utility"] == 0.51
    assert not duel.agents and obs["left"]["action_mask"].sum() == 0
    with pytest.raises(RuntimeError, match="Reset"):
        duel.step(dict(left=2, right=3))
    assert duel.reset(options=dict(index=2))[0]["left"]["short"].max() < 1
