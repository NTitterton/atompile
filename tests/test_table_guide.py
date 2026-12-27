"""Find exactly the published shards with no model, network access or full parent copy."""

import base64
import importlib
import json
from pathlib import Path

import pytest
from test_download_tables import fake as fake
from test_download_tables import module as module

from atompile import cli, guide


@pytest.mark.parametrize("fake", [None, "repairs"], indirect=True)
def test_every_chunk_and_exact_transfer(module, fake, tmp_path):
    build = importlib.import_module("table_guide")
    key = "atompile"
    module.obtain(key, out=tmp_path, tables=[("info", "test")])
    ref, pin = module.releases()[key]
    schemas = []
    actual = build.edition(tmp_path, tmp_path, key, dict(ref, branch="main"), pin, schemas)
    actual.update(archive="1" * 40, revision="0" * 40)
    book = guide.validate(dict(format=guide.FORMAT, editions={key: actual}, schemas=schemas))
    assert json.loads(build.render(book)) == book
    [(label, t)] = guide.entries(book, words=["Info", "iD"])
    assert label == key and schemas == [[["id", "int64"]]]
    for offset in range(6):
        for take in (1, 2, 3, 20, None):
            estimate = guide.describe(book, key, t, offset=offset, take=take)
            full = module.obtain(
                key, out=tmp_path, tables=[("info", "test")], offset=offset, take=take, verify=True
            )
            seen = estimate["selection"]
            assert seen["bytes"] == full["bytes"] and seen["files"] == full["files"]
            for field in ("selected_rows", "stored_rows", "offset"):
                assert seen[field] == full["tables"][0][field]
    (tmp_path / key / "data/info/test/2.parquet").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Unverified"):
        build.edition(tmp_path, tmp_path, key, dict(ref, branch="main"), pin, [])


def test_offline_find_command_and_pinned_registry(module, capsys):
    book = guide.read()
    editions = module.releases()
    assert book["editions"].keys() == editions.keys()
    for key, (ref, pin) in editions.items():
        item = book["editions"][key]
        assert item["manifest"] == pin
        for field in ("archive", "revision", "branch"):
            assert item[field] == ref[field]

    def find(*args):
        cli.run(cli.parser().parse_args(["find", *args]))
        return capsys.readouterr().out

    row = json.loads(
        find(
            "--edition",
            "repairs",
            "--field",
            "probabilities",
            "--config",
            "edits",
            "--split",
            "test",
            "--json",
        )
    )[0]
    assert row["selection"]["selected_rows"] == 1
    assert row["selection"]["bytes"] >= row["selection"]["parquet_bytes"] > 0
    assert len(row["commands"]) == 4
    output = find("--edition", "repairs", "edits", "--split", "test", "--commands")
    assert "scripts/download_tables.py repairs --table edits test --take 1" in output
    assert "--plan" in output and "--verify" in output
    assert "--schema" in output and "atompile inspect" in output
    assert (
        find("--edition", "repairs", "--field", "probabilities", "--schema").count("probabilities")
        > 0
    )
    with pytest.raises(ValueError, match="Select one"):
        find("--commands")
    assert json.loads(find("absentword1234", "--json")) == []


def test_empty_invalid_and_boundary_ranges():
    parts = [[10, 900], [20, 10]]
    assert guide.sizes(parts, 9, 2) == dict(
        selected_rows=2, stored_rows=30, parquet_bytes=910, shards=2
    )
    assert guide.sizes(parts, 10, 1)["parquet_bytes"] == 10
    for offset, n in [(30, None), (-1, 1), (4, 0), (0, True)]:
        with pytest.raises(ValueError):
            guide.sizes(parts, offset, n)
    doc = guide.read()
    doc["editions"]["bad path"] = doc["editions"]["repairs"]
    with pytest.raises(ValueError):
        guide.validate(doc)


def test_json_inspection_preserves_binary():
    payload = bytes(range(256))
    converted = json.loads(json.dumps({"raw": payload}, default=cli.binary_cell))
    assert base64.b64decode(converted["raw"]["$base64"], validate=True) == payload
    with pytest.raises(TypeError):
        cli.binary_cell(Path("other"))
