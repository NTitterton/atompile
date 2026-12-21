"""Recover all moves without changing the smaller game's rewards or admitting invalid cases."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile.fetch import digest
from nanollm.gears import cycle_game
from nanollm.gears import turn_arrays as ta


def test_rules_and_order():
    cfg = json.loads(Path("configs/full-policy.json").read_bytes())
    schedule = json.loads(Path("reports/full-menu.json").read_bytes())
    assert digest(Path("reports/full-menu.json")) == cfg["schedule"]
    assert tuple(schedule["action_order"]) == ta.CODES
    assert len(set(ta.CODES)) == ta.N == 75
    assert cfg["reward"] == ta.RULE == cycle_game.RULE
    assert cfg["rank"] * (ta.N + ta.WIDTH) == 189120
    assert ta.CASES == cycle_game.CASES
    a, b = (json.loads(Path(f"reports/full-{k}.json").read_bytes()) for k in ("states", "short"))
    assert a["protocol"] == b["protocol"] == digest(Path("configs/full-policy.json"))
    assert a["arrays"] == b["arrays"] == digest(Path(ta.__file__))
    for role, n in ta.SIZES.items():
        x, y = a["roles"][role], b["roles"][role]
        assert n == x["states"]["rows"] == x["prompts"]["rows"] == y["short"]["rows"]
        assert x["states"]["order"] == x["prompts"]["order"] == y["short"]["order"]
        assert x["source"]["sha256"] == cfg["inputs"][role]
        assert x["max_log_partition_error"] == 0
        assert y["grades"] == n * ta.N * 36


def test_legacy_game_is_a_slice():
    row = json.loads(Path("examples/drive/cycle-play.json").read_bytes())["episode"]
    small = cycle_game.Competition([row])
    codes = small.requests[0].codes
    data = np.zeros((1, ta.N, 4))
    data[0, [ta.CODES.index(c) for c in codes]] = cycle_game.delivery(row)
    game = ta.Game((dict(id=row["id"], prompt=row["prompt"]),), data, data > 0)
    assert len(game) == 1
    for i, x in enumerate(codes):
        for j, y in enumerate(codes):
            assert game.match(0, x, y) == small.match(0, i, j)
    for index, left in [(True, codes[0]), (1, codes[0]), (0, "999"), (0, 0)]:
        with pytest.raises(ValueError):
            game.match(index, left, codes[1])
    with pytest.raises(ValueError):
        ta.Game(game.questions, data, np.zeros_like(data, dtype=bool))
    with pytest.raises(ValueError):
        ta.Game((dict(id=row["id"], prompt="changed"),), data, data > 0)


@pytest.mark.parametrize("horizon", [4, 36])
def test_duel(horizon):
    x = np.full((2, 3, horizon), 0.51)
    y = np.full_like(x, 0.5)
    assert ta.duel(x, y) == pytest.approx(np.full((2, 3), 0.005))
    x[0, 1, 2] = 0.0
    assert np.array_equal(ta.duel(y, x), -ta.duel(x, y))
    assert ta.duel(x, y)[0, 1] < -0.1
    with pytest.raises(ValueError):
        ta.duel(x, y[:1])
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        ta.duel(x, y)


@pytest.mark.parametrize("name", ta.COLUMNS)
def test_strict_archive(name):
    fields = ta.COLUMNS[name]
    data = {k: np.zeros((2, *shape), dtype=dt) for k, (dt, shape) in fields.items()}
    if name == "states":
        data["hidden"][1, 0] = 1.5
    ids = ["a", "b"]
    table = ta.pack(name, ids, **data)
    batches = table.to_batches(max_chunksize=1)
    assert all(
        np.array_equal(data[k], a)
        for k, a in ta.unpack(name, pa.Table.from_batches(batches), ids).items()
    )
    with pytest.raises(ValueError):
        ta.unpack(name, table, ids[::-1])
    with pytest.raises(ValueError):
        ta.pack(name, ["b", "b"], **data)
    if name == "states":
        data["hidden"][0, 1] = np.float32(0.11)
    else:
        data["delivery"][1, 4, 1] = 0.5
    with pytest.raises(ValueError):
        ta.unpack(name, ta.pack(name, ids, **data), ids)
    if name == "cycles":
        data["delivery"][:] = 0
        data["motion"][0, 1, 2] = -1
        with pytest.raises(ValueError):
            ta.unpack(name, ta.pack(name, ids, **data), ids)
    with pytest.raises(ValueError):
        ta.pack(name, ids, **{k: a.astype(np.int16) for k, a in data.items()})
