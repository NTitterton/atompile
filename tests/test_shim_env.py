"""Training-only PettingZoo access with no outcome in the initial observation."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from pettingzoo.test import parallel_api_test, parallel_seed_test

from atompile import shim_game as game
from nanollm.rival.game import Installation
from nanollm.workshop import drive_replay, shim_archive, shims
from nanollm.workshop.shim_env import DESIGNER as D
from nanollm.workshop.shim_env import TESTER as T
from nanollm.workshop.shim_env import ShimDuel


def make(zero=False, invert=False):
    site = Installation(0, 0, 0, 0, 0, 0) if zero else shims.sites()["train"][0]
    labels = [
        dict(passed=[int((i % 3 == 0 or j == i % 3) != invert) for j in range(8)], work=0.0)
        for i in range(6)
    ]
    return shim_archive.game_row("train", 0, site, labels)


@pytest.fixture
def fake(monkeypatch):
    def factory(**flags):
        raw = game.validate(make(**flags))
        monkeypatch.setattr(game, "training", lambda *args, **kwargs: iter([raw]))
        return ShimDuel()

    return factory


def test_protocol(fake):
    parallel_api_test(fake(), num_cycles=10)
    parallel_seed_test(fake, num_cycles=10)


def test_observations_hide_rewards(fake):
    left, right = fake(), fake(invert=True)
    a, ia = left.reset(seed=5)
    b, ib = right.reset(seed=5)
    assert ia == ib
    assert all(set(ia[player]) == {"id", "prompt", "actions"} for player in (D, T))
    for k, value in a[D].items():
        assert np.array_equal(value, b[D][k])
        assert not np.shares_memory(value, a[T][k])
    for bad in (True, -1, 6, "A", 5.3):
        with pytest.raises(ValueError):
            left.step({D: bad, T: 0})
    with pytest.raises(ValueError):
        left.step({D: 1})
    x = left.step({D: np.int64(0), T: 7})
    y = right.step({D: 0, T: 7})
    assert x[1][D] == 1 and y[1][D] == 0
    assert x[-1][T]["case"] == "cold_reverse" and x[-1][T]["drive"] == "torque"
    assert not left.agents
    with pytest.raises(RuntimeError):
        left.step({D: 0, T: 0})
    with pytest.raises(ValueError):
        left.reset(options={"split": "test"})
    with pytest.raises(ValueError):
        left.reset(options={"id": "test.0000"})


def test_all_cells(fake):
    env = fake()
    row = make()
    table = game.matrix(row)
    for i, letter in enumerate(game.CODES):
        for j in range(8):
            env.reset(options={"id": "train.0000"})
            _, r, done, stop, info = env.step({D: i, T: j})
            assert done == {D: True, T: True} and not any(stop.values())
            assert r[D] == -r[T] == table[i, j]
            assert info[D]["uniform_score"] == table[i].mean()
            brief = game.request(row, letter)
            assert info[T]["request"] == brief
            design, site = drive_replay.request(brief)
            assert design == shims.choices(site)[i] and site == shims.sites()["train"][0]
    with pytest.raises(ValueError):
        game.request(row, "AB")


def test_reject_corrupt_training_rows():
    row = game.validate(make(zero=True))
    for k, v in [
        ("stage", "refine"),
        ("score", [1] * 6),
        ("candidate", list(range(6))),
        ("work", [float("inf")] * 6),
    ]:
        with pytest.raises(ValueError):
            game.validate(dict(row, **{k: v}))
    changed = deepcopy(row)
    changed["passed"][3][0] = 0
    changed["score"][3] = 7 / 16
    with pytest.raises(ValueError, match="Equivalent"):
        game.validate(changed)


def test_shims_game_table_if_installed():
    if not shim_archive.RECEIPT.is_file():
        pytest.skip("Shims dataset not built yet")
    folder = Path("artifacts/tables/shims")
    if not (folder / "data/games/train").is_dir():
        folder = shim_archive.FOLDER
    if not (folder / "data/games/train").is_dir():
        pytest.skip("Download the Shims games table")
    sha = shim_archive.fit.read(shim_archive.RECEIPT)["sha256"]
    env = ShimDuel(folder, sha256=sha)
    assert len(env.ids) == 1536
    parallel_api_test(env, num_cycles=32)


def test_reference_strategies():
    example = make()
    recorded = [
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 0, 1, 1, 1, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 0, 1, 0],
    ]
    example.update(passed=recorded, score=[0.25, 0.125, 0.3125, 0.375, 0.4375, 0.375])
    p, q, v = game.equilibrium(example)
    assert v == pytest.approx(0.25)
    assert p[3] == pytest.approx(0.5)
    assert p[4] + p[5] == pytest.approx(0.5)
    assert q[7] == pytest.approx(0.5)
    assert np.allclose(game.matrix(example) @ q <= v + 1e-9, True)
    assert game.equilibrium(make())[2] == 1.0
    for value in (0, 1):
        row = dict(passed=[[value] * 8] * 6, score=[float(value)] * 6)
        assert game.equilibrium(row)[2] == value
