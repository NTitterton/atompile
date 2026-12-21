"""Check the portable v1 table directory against the independent snapshot pins."""

import csv
import importlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("describe_tables")


def test_nested_column_accounting(script, tmp_path):
    book = Package(tmp_path / "sample")
    for i in range(2):
        path = tmp_path / f"sample{i}.parquet"
        pq.write_table(
            pa.table(dict(a=[1, 2, 3], b=[{"x": [1.0, 2.0], "v": i}] * 3)), path, row_group_size=2
        )
        book.table("sample", "train", path)
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    book.finish(card, "Sample", "sample", {})
    data = Snapshot(book.path)
    (table,) = data.tables()
    result, amounts = script.inspect(data, table)
    assert result["row_groups"] == 4 and result["columns"] == "a b"
    assert set(amounts) == {"a", "b"}
    assert 0 < sum(amounts.values()) == result["page_bytes"] < table["bytes"]
    with pytest.raises(ValueError, match="metadata"):
        script.inspect(data, dict(table, bytes=1))


def test_all_v1_tables(script):
    folder = Path("reports")
    report = json.loads((folder / "storage.json").read_bytes())
    index = json.loads((folder / "snapshots.json").read_bytes())["snapshots"]
    assert digest(folder / "snapshots.json") == report["index"]
    assert digest(folder / "tables.csv") == report["csv"]
    with (folder / "tables.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == len({(r["edition"], r["config"], r["split"]) for r in data}) == 231
    assert set(report["datasets"]) == {k for k, v in index.items() if v["kind"] == "dataset"}
    for name, summary in report["datasets"].items():
        assert summary["manifest"] == index[name]["sha256"]
        rows = [r for r in data if r["edition"] == name]
        assert len(rows) == summary["splits"]
        tables = {r["config"] for r in rows}
        assert len(tables) == summary["tables"]
        assert tables == set(summary["column_page_bytes"])
        assert sum(int(r["shards"]) for r in rows) + summary["other_files"] == index[name]["files"]
        assert sum(int(r["bytes"]) for r in rows) + summary["other_bytes"] == index[name]["bytes"]
        for t in tables:
            parts = [r for r in rows if r["config"] == t]
            columns = summary["column_page_bytes"][t]
            assert sum(columns.values()) == sum(int(r["page_bytes"]) for r in parts)
            assert all(set(r["columns"].split()) == set(columns) for r in parts)
        if name == "atompile":
            mapping = script.sections(tables)
            assert len(mapping) == 98 and all(mapping[r["config"]] == r["section"] for r in rows)
            assert Counter(mapping.values()) == {
                g: s["tables"] for g, s in summary["groups"].items()
            }
            with pytest.raises(ValueError, match="groups"):
                script.sections(tables | {"new_table"})
