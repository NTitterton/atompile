"""Exercise both edit menus, information boundaries and training-only replay."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import joint
from nanollm.gears import joint_game as board
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_picker as jp
from nanollm.gears import joint_trials as trial


@pytest.fixture(scope="module")
def sample():
    rows, h = jm.questions()
    kept = trial.indices(rows, "train", joint.settings())
    rows = [rows[i] for i in kept]
    n = len(rows)
    # Simulated options and labels. Only the text and state come from the actual benchmark.
    actions = np.arange(n * 15, dtype=np.int16).reshape(n, 15) % 75
    stock = jm.fast_command.grid().data[jm.PAIR_INDEX]
    bank = jm.Bank(np.repeat(stock[None], 15, axis=0))
    data = jp.observe(bank, [r["prompt"] for r in rows], h[kept], actions)
    prompts = board.Requests(tuple(rows), actions, data)
    d = np.random.default_rng(18).uniform(size=(n, 15, 4))
    d[:, 8] = [0.4, 0.8, 0.4, 0.0]
    d[:, 1] = [0.8, 0.8, 0.8, 0.8]
    return board.Game(prompts, d, d > 0)


def test_held_out_data_unnecessary(sample, tmp_path):
    pkg = Package(tmp_path / "joint", link_large=False)
    for name, t in (("requests", sample.requests.table()), ("payoffs", sample.table())):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(t, path, row_group_size=16)
        pkg.table(name, "train", path)
    card = tmp_path / "card.md"
    card.write_text("# Fixture\n\n{{COUNTS}}")
    pkg.finish(card, "Joint test", "requests", {})
    sha = digest(pkg.path / "manifest.json")
    game = board.Game.open(pkg.path, sha256=sha)
    assert len(game) == 160
    assert game.requests.table().equals(sample.requests.table())
    assert game.table().equals(sample.table())
    (pkg.path / "data/payoffs/train/payoffs.parquet").unlink()
    inputs = board.Requests.open(pkg.path, sha256=sha)
    assert inputs.ids == sample.requests.ids
    with pytest.raises((FileNotFoundError, ValueError)):
        board.Game.open(pkg.path, sha256=sha)
    for pin in ("", None, "0" * 64):
        with pytest.raises(ValueError):
            board.Requests.open(pkg.path, sha256=pin)


def test_consistency(sample):
    data = sample.requests
    with pytest.raises(ValueError, match="Geometry"):
        board.Requests(data.rows, np.roll(data.actions, 1, axis=1), data.inputs)
    with pytest.raises(ValueError, match="identity"):
        board.Requests((dict(data.rows[0], id="bad"), *data.rows[1:]), data.actions, data.inputs)
    with pytest.raises(ValueError, match="outcomes"):
        board.Game.decode(data, sample.table().take(pa.array(np.arange(len(sample))[::-1])))
    with pytest.raises(ValueError, match="positive credit"):
        board.Game(data, sample.credit, ~sample.passed)
    with pytest.raises(ValueError, match="table"):
        board.Requests.decode(data.table().replace_schema_metadata({}))
    with pytest.raises(ValueError, match="position"):
        board.Requests(data.rows, data.actions.astype(np.int32), data.inputs)


def test_simultaneous_utility(sample):
    a = np.full(len(sample), 8)
    obj = sample.score(a, "matched")
    assert obj["complete"] == 0 and obj["passed"] == 3 * len(sample)
    assert obj["utility"] == pytest.approx(0.2)
    game = sample.matrices("matched")
    assert game.shape == (len(sample), 8, 4)
    for k in range(4):
        value, details = sample.play(11, 1, k, "matched")
        assert value == pytest.approx([0.4, 0.6, 0.4, 0.2][k])
        assert value == game[11, 1, k]
        assert details["program"] == 8 and details["case"] == jm.ta.CASES[k]
        assert details["code"] == sample.requests.code(11, 8)
        assert sample.play(11, 1, k)[0] == pytest.approx(0.8)
    np.testing.assert_allclose(
        game.min(-1), trial.utility(sample.credit[:, joint.LIBRARIES["matched"]])
    )
    with pytest.raises(ValueError, match="program"):
        sample.score(a)
    for row, i, k in [(0, 1, 4), (-1, 0, 0), (0, False, 0), (0, 8, 1)]:
        with pytest.raises(ValueError):
            sample.play(row, i, k)


def test_environment(sample):
    env = pytest.importorskip("nanollm.joint_duel", exc_type=ModuleNotFoundError)
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import parallel_api_test, parallel_seed_test

    def make():
        return env.JointDuel(sample, menu="matched")

    parallel_api_test(make(), num_cycles=32)
    parallel_seed_test(make)
    check_env(env.DesignerEnv(make()), skip_render_check=True)
    duel = make()
    views, info = duel.reset(seed=87, options=dict(index=42))
    assert info["designer"]["request_id"] == sample.requests.ids[42]
    x = views["designer"]
    assert set(x) == {"request", "hidden", "candidates", "programs", "codes"}
    assert x["programs"].tolist() == [0, 8, 9, 10, 11, 12, 13, 14]
    for k, v in x.items():
        np.testing.assert_array_equal(v, views["tester"][k])
        assert not np.shares_memory(v, views["tester"][k])
        v.fill(0)
    with pytest.raises(ValueError):
        duel.step({"designer": 0})
    actions = dict(designer=1, tester=np.int64(3))
    empty, rewards, done, cut, result = duel.step(actions)
    assert rewards["designer"] == pytest.approx(0.2)
    assert rewards["tester"] == -rewards["designer"]
    assert result["tester"]["program"] == 8 and result["designer"]["case"] == "reverse"
    assert all(done.values()) and not any(cut.values())
    assert all(not v.any() for s in empty.values() for v in s.values())
    with pytest.raises(RuntimeError):
        duel.step(actions)
    learner = env.DesignerEnv(make(), tester=np.tile([0, 1, 0, 0], (len(sample), 1)))
    learner.reset(seed=1, options={"index": 140})
    _, r, _, _, extra = learner.step(1)
    assert r == pytest.approx(0.6) and extra["case"] == "near"
    with pytest.raises(ValueError):
        env.DesignerEnv(make(), tester=np.zeros((len(sample), 4)))
