"""Public Shims tables without model downloads or scoring test simulations."""

from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.rival import game, league
from nanollm.workshop import shim_archive as data
from nanollm.workshop import shims


def labels():
    return [dict(passed=[int(j != k) for k in range(8)], work=0.25) for j in range(6)]


def test_cut_graphs():
    table = data.rotors()
    assert len(table) == 2
    assert table["mask"].to_pylist() == [0, 963]
    assert sum(len(x) for x in table["atomic_numbers"].to_pylist()) == 15792
    assert sum(len(x) for x in table["bond_index"].to_pylist()) == 23880
    assert all(len(x) == 64 for x in table["source"].to_pylist())


def test_duplicated_games(tmp_path):
    site = game.Installation(1, 0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="Equivalent"):
        data.game_row("train", 0, site, labels())
    row = data.game_row("train", 0, site, labels()[:3] * 2)
    assert row["score"] == [7 / 16] * 6
    assert row["candidate"] == [0, 1, 2] * 2
    table = pa.Table.from_pylist([row], schema=data.GAMES)
    path = tmp_path / "games.parquet"
    pq.write_table(table, path)
    back = pq.read_table(path)
    assert back.equals(table)
    assert back.to_pylist() == [row]


def test_decisions_expose_residual_tester_and_no_moves():
    row = data.game_row("test", 0, game.Installation(0, 1, -1, 0, 0, 0), labels())
    z = {"base": [[0.0, 1.0] + [0.0] * 4 + [7.0] + [0.0] * 7]}
    picks = {"base": [1]}
    for seed in shims.settings()["fit"]["seeds"]:
        for policy in data.fit.POLICIES:
            key = data.fit.name(seed, policy)
            if policy == "tester":
                z[key] = [[6.0] + [0.0] * 7]
                picks[key] = [1]
            else:
                z[key] = [[0.0] * 6]
                picks[key] = [0]
    controls = {k: [0] for k in ("fixed", "adjusted", "best", "neighbors")}
    report = dict(
        scores=dict(choices=picks, logits=z),
        alternate=dict(choices=deepcopy(picks)),
        controls=controls,
    )
    out = list(data.decisions(row, 0, report))
    assert len(out) == 17
    table = pa.Table.from_pylist(out, schema=data.DECISIONS)
    assert out == table.to_pylist()
    assert table["logits"].null_count == 4
    for v in out:
        if v["role"] == "tester":
            assert v["logits"] == [-1.0] + [0.0] * 7
            assert v["symbol"] == "1"
            assert v["score"] is None and v["candidate"] is None
        else:
            assert v["score"] == 7 / 16
    report["scores"]["choices"]["base"][0] = 4
    with pytest.raises(ValueError):
        list(data.decisions(row, 0, report))


def test_receipt_restore_limits(tmp_path, monkeypatch):
    key = "site-0000.json.gz"
    monkeypatch.setattr(data, "evidence_paths", lambda split: [("train", key)])
    first = tmp_path / "train" / key
    league.store(first, dict(request=1))
    table = data.receipts(tmp_path, "train")
    dest = tmp_path / "recovered"
    data.restore(dest, "train", table)
    assert digest(first) == digest(dest / "train" / key)
    with pytest.raises(ValueError, match="Incomplete"):
        data.restore(tmp_path / "empty", "train", table.slice(0, 0))
    with pytest.raises(ValueError, match="Unrecognized"):
        data.restore(tmp_path / "duplicate", "train", pa.concat_tables([table, table]))
    rows = table.to_pylist()
    rows[0]["file"] = "../../record"
    with pytest.raises(ValueError, match="Unrecognized"):
        data.restore(tmp_path / "outside", "train", pa.Table.from_pylist(rows, schema=table.schema))


@pytest.mark.skipif(not data.RECEIPT.exists(), reason="Shims public game matrices not built yet")
def test_full_public_games():
    note = data.fit.read(data.RECEIPT)
    path = Path("artifacts/tables/shims")
    if not (path / "data/games/test").is_dir() or not (path / "data/games/train").is_dir():
        path = data.FOLDER
    if not (path / "data/games/train").is_dir():
        pytest.skip("Retrieve Shims games to check both splits")
    db = data.Snapshot(path, sha256=note["sha256"])
    for split in data.SPLITS:
        restored = data.recover_labels(db, split)
        for stage, group in restored.items():
            assert len(group) == shims.settings()["panels"][stage]["count"]
