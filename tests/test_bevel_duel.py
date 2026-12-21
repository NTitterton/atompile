"""Reproduce the bearing game from training data and check its one-shot RL interface."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.bevel import data, game


def test_average_strategies():
    ref = json.loads(Path("reports/bevel-shortlist.json").read_text())
    g = game.Game()
    assert g.game.shape == (2592, 15)
    assert g.credit.size == 31104 and int(g.passed.sum()) == 17621
    assert (g.credit[~g.passed] == 0).all()
    assert np.array_equal(g.pairs, ref["pairs"])
    assert np.allclose(g.probability.sum(1), 1)
    assert np.allclose(g.game.mean(1), ref["training_mean"])
    assert np.allclose(g.game.min(1), ref["security"])
    assert g.game.min(1).argmax() == ref["pure"] == 1885
    assert g.game.mean(1).argmax() == ref["mean"] == 1789
    assert g.design(1858).input_tube == 1 / 16
    assert g.design(1280, case=1).mount.drive == 1.25
    assert g.design(1858, case=3).phase == 0.01
    p, q = g.self_play()
    for actual, target in [(p, ref["probability"]), (q, ref["testers"])]:
        np.testing.assert_allclose(actual, target, rtol=0, atol=1e-12)
    for key, value in g.bounds(p, q).items():
        assert value == pytest.approx(ref["curve"][-1][key], abs=1e-12)
    for args in [
        (p * 1.1, q),
        (np.ones(1), q),
        (p, q * np.nan),
        (p, np.r_[-1.0, 2.0, np.zeros(13)]),
    ]:
        with pytest.raises(ValueError):
            g.bounds(*args)
    for schedule in (dict(rounds=0), dict(rate=True), dict(rate=np.nan)):
        with pytest.raises(ValueError):
            g.self_play(**schedule)
    for i in (0.5, True, -1, np.int64(2592)):
        with pytest.raises(ValueError):
            g.pay(i, 0)
    with pytest.raises(ValueError):
        g.game[0, 0] = 1


def test_training_only(tmp_path, monkeypatch):
    with gzip.open("reports/bevel-training.json.gz", "rb") as f:
        sample = json.load(f)["rows"][:2]

    class Rows:
        def __init__(self, path, *, sha256):
            assert path == tmp_path and sha256 == "b" * 64

        @staticmethod
        def batches(name, split, *, batch_size):
            assert (name, split) == ("bearings", "train")
            yield from data.encode(sample, "training").to_batches(max_chunksize=1)

    monkeypatch.setattr(game, "Snapshot", Rows)
    with pytest.raises(ValueError, match="Incomplete"):
        game.Game.open(tmp_path, sha256="b" * 64)
    sample.append(sample[0])
    with pytest.raises(ValueError, match="repeated"):
        game.Game.open(tmp_path, sha256="b" * 64)
    with pytest.raises(ValueError, match="Pin"):
        game.Game.open(tmp_path, sha256="")
    sample[0]["index"] += 1
    with pytest.raises(ValueError):
        game.Game.open(tmp_path, sha256="b" * 64)
    p = tmp_path / "table.parquet"
    p.write_bytes(game.CREDITS.read_bytes()[:-70])
    monkeypatch.setattr(game, "CREDITS", p)
    with pytest.raises(ValueError, match="Changed"):
        game.Game()


def test_parallel():
    api = pytest.importorskip("nanollm.bevel.duel", exc_type=ModuleNotFoundError)
    from pettingzoo.test import parallel_api_test, parallel_seed_test

    parallel_api_test(api.BearingDuel(), num_cycles=32)
    parallel_seed_test(api.BearingDuel)


@pytest.mark.parametrize("expected", [False, True])
def test_one_shot(expected):
    api = pytest.importorskip("nanollm.bevel.duel", exc_type=ModuleNotFoundError)
    g = game.Game()
    duel = api.BearingDuel(g, expected=expected)
    actions = {"designer": np.int64(1858), "tester": 2}
    with pytest.raises(RuntimeError):
        duel.step(actions)
    outputs = []
    for _ in range(2):
        obs, info = duel.reset(seed=567)
        assert all(duel.observation_space(p).contains(o) and not info[p] for p, o in obs.items())
        obs["designer"]["cases"].fill(99)
        assert np.allclose(obs["tester"]["cases"], g.cases)
        assert set(obs["tester"]) == set(obs["designer"]) == {"menu", "cases"}
        assert np.allclose(obs["designer"]["menu"][1858], [1.625, 1.125, 0, 0, 1 / 16])
        for bad in [dict(designer=5), dict(actions, tester=15), dict(actions, designer=False)]:
            with pytest.raises(ValueError):
                duel.step(bad)
        _, rewards, done, trunc, info = duel.step(actions)
        assert all(done.values()) and not any(trunc.values()) and not duel.agents
        with pytest.raises(RuntimeError):
            duel.step(actions)
        record = info["designer"]
        assert record == info["tester"] and record["pair"] == game.PAIR[2]
        value = rewards["designer"]
        assert rewards["tester"] == -value
        if expected:
            assert value == g.pay(1858, 2) and "case" not in record
        else:
            k = record["case"]
            assert record["passed"] == tuple(g.passed[1858, k])
            assert (record["forward"], record["reverse"]) == tuple(g.credit[1858, k])
            assert value == g.utility[1858, k]
        outputs.append((record, rewards))
    assert outputs[0] == outputs[1]
    duel.close()
