import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot


@pytest.fixture
def root(tmp_path):
    book = Package(tmp_path / "snapshot")
    # Deliberately register in reverse filename order. Each file spans three row groups.
    for split, i in (("test", 3), ("train", 2), ("train", 1), ("train", 0)):
        shard = tmp_path / f"{i}.parquet"
        ids = list(range(i * 5, i * 5 + 5))
        pq.write_table(
            pa.table(dict(key=ids, vector=[{"values": [x, x + 1]} for x in ids])),
            shard,
            row_group_size=2,
        )
        book.table("pairs", split, shard)
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    book.finish(card, "Sample", "pairs", {})
    return book.path


def show(root, *args):
    cli.run(cli.parser().parse_args(["inspect", str(root), *args]))


def test_inspect_without_tables(root, capsys):
    path = root / "manifest.json"
    pin = digest(path)
    (root / "data").rename(root / "not-copied")
    show(root, "--sha256", pin)
    result = capsys.readouterr().out
    assert "pairs" in result and "test" in result and "train" in result and pin in result
    show(root, "pairs", "train", "--offset", "8", "--take", "3", "--files")
    assert capsys.readouterr().out.splitlines() == [
        "data/pairs/train/1.parquet",
        "data/pairs/train/2.parquet",
    ]
    with pytest.raises(ValueError, match="SHA-256"):
        Snapshot(root, sha256="bad")
    with pytest.raises(ValueError, match="regular file"):
        show(root, "pairs", "train", "--schema")


def test_inspect_projection(root, capsys):
    show(root, "pairs", "train", "--schema")
    assert "key: int64" in capsys.readouterr().out
    show(root, "pairs", "train", "--offset", "3", "--take", "4", "--columns", "vector")
    assert [json.loads(row) for row in capsys.readouterr().out.splitlines()] == [
        {"vector": {"values": [i, i + 1]}} for i in range(3, 7)
    ]
    with pytest.raises(ValueError, match="columns"):
        show(root, "pairs", "train", "--take", "1", "--columns", "missing")


def test_range_across_shards_and_groups(root):
    book = Snapshot(root)
    train = book.tables("pairs", "train")
    assert len(train) == 1 and train[0]["rows"] == 15 and train[0]["shards"] == 3
    assert train[0]["bytes"] == sum(p.stat().st_size for p in (root / "data/pairs/train").iterdir())
    for offset in range(15):
        for take in (1, 2, 5, 8, 20):
            batches = list(
                book.batches(
                    "pairs", "train", columns=["key"], offset=offset, take=take, batch_size=2
                )
            )
            assert max(map(len, batches)) <= 2
            assert pa.Table.from_batches(batches).to_pydict() == dict(
                key=list(range(offset, min(offset + take, 15)))
            )


def test_only_opens_requested_shards(root):
    book = Snapshot(root)
    (root / "data/pairs/train/0.parquet").unlink()
    path = root / "data/pairs/train/2.parquet"
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + b"x")
    (batch,) = book.batches("pairs", "train", offset=5, take=5)
    assert batch["key"].to_pylist() == list(range(5, 10))
    with pytest.raises(ValueError, match="Unverified"):
        list(book.batches("pairs", "train", offset=10))
    assert next(book.batches("pairs", "test"))["key"][0].as_py() == 15


@pytest.mark.parametrize("change", ["traversal", "split", "counts", "redirect", "rows"])
def test_invalid_manifest_or_redirect(root, change):
    file = root / "manifest.json"
    data = json.loads(file.read_bytes())
    key = "data/pairs/train/0.parquet"
    if change == "traversal":
        data["files"]["data/pairs/train/../0.parquet"] = data["files"].pop(key)
    elif change == "split":
        data["files"][key]["split"] = "test"
    elif change == "counts":
        data["counts"]["pairs"]["train"] += 1
    elif change == "redirect":
        train = (root / key).parent
        train.rename(root / "moved")
        train.symlink_to(root / "moved")
    else:
        data["files"][key]["rows"] += 1
        data["counts"]["pairs"]["train"] += 1
    atomic_json(file, data)
    with pytest.raises(ValueError, match="Invalid table|split counts|regular file|row count"):
        list(Snapshot(root).batches("pairs", "train"))


@pytest.mark.parametrize(
    "args",
    [
        "pairs train --columns key",
        "pairs train --files --columns key --take 2",
        "pairs train --schema --take 2",
        "pairs train --offset 2",
        "pairs train --take 0",
        "pairs train --take 3 --offset 15",
        "pairs train --take 1 --offset -1",
        "pairs --take 2",
        "wrong",
        "pairs other --schema",
    ],
)
def test_bounds(root, args):
    with pytest.raises(ValueError):
        show(root, *args.split())
