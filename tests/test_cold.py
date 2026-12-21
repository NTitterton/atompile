"""Portability of the cold-start games and fail-closed training reads."""

import copy
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from atompile.release import Package
from nanollm.transmission import cold


def records(arm):
    for i, spec in enumerate(cold.builds(arm)):
        for j in range(9):
            k = cold.keys(
                "tooth-index" if arm == "index" else "bidirectional",
                spec[-1:] if arm == "index" else spec[:-1],
                j,
                (j % 8, 0.01 * j, -0.01 * j, 1.0),
                32,
                0.01,
            )
            x, y = (i + j) % 10 / 10, (2 * i + j) % 7 / 7
            yield dict(
                **k,
                forward=x,
                reverse=y,
                forward_pass=x > 0,
                reverse_pass=y > 0,
                floor=min(x, y),
                utility=0.75 * min(x, y) + 0.125 * (x + y),
            )


def store(root, rows):
    temp = root / "data.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=cold.PAIRS), temp)
    pkg = Package(root / "pack")
    pkg.table("pairs", "train", temp)
    pkg.table("pairs", "validation", temp)
    card = root / "card.md"
    card.write_text("# Reader test\n\n{{COUNTS}}\n")
    pkg.finish(card, "Test", "pairs", {})
    (pkg.path / "data/pairs/validation/data.parquet").unlink()
    return pkg.path, digest(pkg.path / "manifest.json")


@pytest.mark.parametrize(("arm", "n"), list(zip(cold.ARMS, [81, 81, 31], strict=True)))
def test_only_training(tmp_path, arm, n):
    path, sha = store(tmp_path, list(records(arm)))
    g = cold.ColdGame.open(path, sha256=sha, arm=arm)
    assert g.game.shape == (n, 84)
    assert g.designs[0, -1] == int(arm == "index")
    assert not g.game.flags.writeable
    x, y = g.self_play(rounds=32)
    bounds = g.bounds(x, y)
    assert bounds["lower"] <= x @ g.game @ y <= bounds["upper"]
    for i in (0, n - 1):
        for j in (0, 1, 83):
            assert g.pay(i, j) == pytest.approx(
                0.5 * (np.mean(g.utility[i]) + np.mean(g.utility[i, g.pairs[j]]))
            )
    with pytest.raises(ValueError):
        cold.ColdGame.open(path, sha256=None, arm=arm)
    with pytest.raises(ValueError):
        cold.ColdGame.open(path, sha256="0" * 64, arm=arm)
    with pytest.raises(ValueError):
        g.pay(-1, 0)
    with pytest.raises(ValueError):
        g.play(0, True, None)


def test_inconsistent_records():
    rows = list(records("index"))
    for batch in (rows[:-1], rows + [rows[0]], rows[1:]):
        with pytest.raises(ValueError):
            cold.ColdGame(batch, "index")
    for field, x in [
        ("forward", np.nan),
        ("forward_pass", False),
        ("case", -1),
        ("pair_id", "x"),
        ("utility", 0.25),
        ("floor", 0.25),
        ("pitches", 96),
        ("dt_ps", 0.005),
        ("orientation", "opposed"),
        ("scale", 1.1),
    ]:
        changed = copy.deepcopy(rows)
        changed[1][field] = x
        with pytest.raises(ValueError):
            cold.ColdGame(changed, "index")
    with pytest.raises(ValueError):
        cold.ColdGame(rows, "bogus")


def test_reference_inputs():
    original = cold.keys(
        "bidirectional", ["parallel", 121.55, 3.5, 0.5, 0], 1, (2, 0.0, 0.0, 1.0), 32, 0.01
    )

    def key(k=0, p=32, dt=0.01):
        return cold.keys("tooth-index", [k], 1, (2, 0.0, 0.0, 1.0), p, dt)

    assert key()["pair_id"] == original["pair_id"]
    assert key(p=96)["installation"] == original["installation"]
    assert len({k["pair_id"] for k in [key(), key(1), key(p=96), key(dt=0.005)]}) == 4


def test_play(tmp_path):
    pytest.importorskip("pettingzoo")
    from nanollm.transmission.cold_env import ColdDuel

    path, sha = store(tmp_path, list(records("index")))
    g = cold.ColdGame.open(path, sha256=sha, arm="index")
    for expected in (True, False):
        env = ColdDuel.open(path, sha256=sha, arm="index", expected=expected)
        prev = None
        for _ in range(2):
            obs, _ = env.reset(seed=77)
            assert all(env.observation_space(k).contains(v) for k, v in obs.items())
            obs["designer"]["menu"].fill(0.0)
            _, pay, done, truncated, info = env.step({"designer": 5, "tester": 70})
            assert all(done.values()) and not any(truncated.values())
            assert pay["tester"] == -pay["designer"]
            facts = info["tester"]
            assert facts["pair"] == cold.TRIPLES[70]
            result = g.pay(5, 70) if expected else g.utility[5, facts["case"]]
            assert pay["designer"] == result
            assert prev is None or prev == info
            prev = info


def test_released_games():
    file = Path("reports/cold-starts-audit.json")
    if not file.exists():
        pytest.skip("Run the full archive check first")
    info = json.loads(file.read_bytes())
    assert info["unique_training_pairs"] == 1737
    assert set(info["games"]) == set(cold.ARMS)
    assert info["installations"] == dict(
        train=9, validation=33, test=64, repeat=64, duration=16, duration_repeat=16
    )
    assert sum(v["trials"] for v in info["studies"].values()) == 4982
