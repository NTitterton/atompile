"""Check training-only PettingZoo access and both players' expected single-move rewards."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from pettingzoo.test import parallel_api_test, parallel_seed_test

from atompile import five_brakes
from atompile.practice import parse
from examples.benchmark import two_cuts as paper
from nanollm.workshop import two_cuts_env as game

DESIGN, CHECK = game.PLAYERS


@pytest.fixture(scope="module")
def practice():
    return paper.practice(paper.drawings())["practice.jsonl"]


@pytest.fixture(scope="module")
def env(practice):
    return game.TwoCuts(practice)


def test_interface_and_seed(env, practice):
    parallel_api_test(env, num_cycles=16)
    parallel_seed_test(lambda: game.TwoCuts(practice), num_cycles=16)
    env.reset(seed=13)
    one = [env.reset()[1][DESIGN]["id"] for _ in range(12)]
    env.reset(seed=13)
    assert one == [env.reset()[1][CHECK]["id"] for _ in range(12)] and len(set(one)) > 1


def test_practice_only(tmp_path, practice, env):
    p = tmp_path / "table"
    p.write_bytes(practice)
    assert game.TwoCuts(p).ids == env.ids
    other = tmp_path / "alt"
    other.symlink_to(p)
    with pytest.raises(ValueError):
        game.TwoCuts(other)
    for data in (
        practice[:-1],
        b"",
        practice.replace(b"train", b"other", 1),
        b"x" * (game.LIMIT + 1),
    ):
        with pytest.raises(ValueError):
            game.TwoCuts(data)
    for options in (
        {"id": "cuts-test-0000"},
        {"id": "cuts-repeat-0003"},
        {"split": "test"},
        {"id": 0},
        [],
    ):
        with pytest.raises(ValueError):
            env.reset(options=options)
    with pytest.raises(ValueError):
        game.TwoCuts(practice, mode="grade")


def test_simultaneous_step(env):
    a, info = env.reset(options={"id": "cuts-train-0000"})
    assert info[DESIGN]["drawing"] == info[CHECK]["drawing"] == "3230313002X11Y21"
    assert info[DESIGN]["actions"][9] == "21" and info[CHECK]["actions"][9] == 9
    assert info[DESIGN]["prompt"] != info[CHECK]["prompt"]
    assert set(info[DESIGN]) == set(info[CHECK]) == {"id", "drawing", "prompt", "actions"}
    assert (
        a[DESIGN].tolist() == a[CHECK].tolist() == [3, 2, 3, 0, 3, 1, 3, 0, 0, 2, 4, 1, 1, 5, 2, 1]
    )
    a[DESIGN][:] = 0
    assert a[CHECK][10] == 4
    for actions in ({DESIGN: 0}, {CHECK: 1}, {CHECK: 1, DESIGN: 0, "extra": 1}, [], None):
        with pytest.raises(ValueError):
            env.step(actions)
    for z in (False, np.bool_(True), 2.5, "1", 16, -1, None):
        for actor in game.PLAYERS:
            with pytest.raises(ValueError):
                env.step({DESIGN: 2, CHECK: 3, actor: z})
    final, reward, ended, truncated, info = env.step({DESIGN: np.int64(9), CHECK: 0})
    assert all(ended.values()) and not any(truncated.values()) and env.agents == []
    assert final[DESIGN][10] == 4 and info[DESIGN] == info[CHECK]
    assert info[CHECK]["completed"] == "3230313002211121"
    assert info[DESIGN]["score"] == 40932294 / 128000000
    assert info[DESIGN]["opening_regret"] == 897541
    assert reward == {DESIGN: 0.33702112890625, CHECK: 0.126918931640625}
    info[DESIGN]["answer"] = "00"
    assert info[CHECK]["answer"] == "21"
    with pytest.raises(RuntimeError):
        env.step({DESIGN: 0, CHECK: 3})


@pytest.mark.parametrize("mode", ["opening", "training"])
def test_each_action_against_direct_mixture(practice, mode):
    env = game.TwoCuts(practice, mode=mode)
    bank = practice.splitlines()
    for ix in (0, 1007, 1919):
        row = parse(bank[ix])
        table = np.array([row["payoffs"][k] for k in paper.CODES]) / row["divisor"]
        losses = table.max(axis=0)[None, :] - table
        for i, j in product(range(16), repeat=2):
            env.reset(options={"id": row["id"]})
            _, reward, _, _, info = env.step({DESIGN: i, CHECK: j})
            x = table[i, j]
            y = losses[i, j]
            if mode == "training":
                x = 0.75 * table[i].mean() + 0.25 * x
                y = 0.25 * losses[:, j].mean() + 0.75 * y
            assert reward[DESIGN] == pytest.approx(x, abs=3e-16)
            assert reward[CHECK] == pytest.approx(y, abs=3e-16)
            assert info[DESIGN]["score"] == pytest.approx(table[i].mean(), abs=3e-16)
            assert info[CHECK]["opening"] == j and info[DESIGN]["answer"] == paper.CODES[i]


def test_table_adapter(monkeypatch, practice, env):
    db = object()

    def exported(store, split):
        assert store is db and split == "train"
        for line in practice.splitlines():
            row = parse(line)
            yield SimpleNamespace(
                id=row["id"], drawing=row["drawing"], openings=tuple(row["payoffs"].values())
            )

    monkeypatch.setattr(five_brakes, "games", exported)
    replay = game.TwoCuts.from_archive(db)
    assert replay.ids == env.ids
    assert replay.reset(seed=57)[1] == env.reset(seed=57)[1]
    assert replay.step({DESIGN: 11, CHECK: 8})[1:] == env.step({DESIGN: 11, CHECK: 8})[1:]
