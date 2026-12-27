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
        assert item["public_manifest"] == ref["manifest"]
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
    assert "atompile download repairs --table edits test --take 1" in output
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


def test_installed_download_uses_both_public_pins(module, fake, tmp_path, monkeypatch, capsys):
    """No project scripts or Hub package are needed once a partial copy is present."""
    import sys

    from atompile import tables

    ref, sha = module.releases()["atompile"]
    book = {
        "editions": {
            "atompile": dict(
                revision=ref["revision"],
                archive=ref["archive"],
                public_manifest=ref["manifest"],
                manifest=sha,
                tables=[dict(config="info", split="test", parts=[[2, 1], [2, 1], [2, 1]])],
            )
        }
    }
    monkeypatch.setattr(guide, "read", lambda: book)
    _, calls = fake

    def run(*args):
        cli.run(
            cli.parser().parse_args(
                [
                    "download",
                    "--table",
                    "info",
                    "test",
                    "--offset",
                    "1",
                    "--take",
                    "3",
                    "--out",
                    str(tmp_path),
                    *args,
                ]
            )
        )
        return json.loads(capsys.readouterr().out)

    plan = run("--plan")
    assert calls == [("new", "manifest.json"), ("archive", "manifest.json")]
    assert plan.pop("missing_bytes") > 0
    assert run() == plan
    before = list(calls)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert run("--verify") == plan
    assert plan["tables"][0]["stored_rows"] == 4
    assert plan["tables"][0]["selected_rows"] == 3
    assert plan["manifest"] == sha
    assert (
        tables.obtain(tables=[("info", "test")], out=tmp_path, offset=1, take=3, verify=True)
        == plan
    )
    assert calls == before
    with pytest.raises(RuntimeError, match="hub extra"):
        tables.obtain(tables=[("info", "test")], out=tmp_path)
    r = book["editions"]["atompile"]
    for field in ("manifest", "public_manifest"):
        pin = r[field]
        r[field] = "0" * 64
        with pytest.raises(ValueError, match="Wrong file"):
            run("--verify")
        r[field] = pin


def test_invalid_installed_download_never_starts_transfer(tmp_path):
    from atompile import tables

    out = tmp_path / "unused"
    for name, t, opts in (
        ("../outside", [], {}),
        ("atompile", [], {}),
        ("repairs", [], dict(rotors=True)),
        ("atompile", [("wrong", "test")], {}),
        ("repairs", [("edits", "test")], dict(offset=10**9)),
        ("repairs", [("edits", "test")], dict(take=0)),
        ("repairs", [("edits", "test")], dict(limit_mb=-1)),
        ("repairs", [("edits", "test")] * 2, dict(offset=1)),
    ):
        with pytest.raises(ValueError):
            tables.obtain(name, tables=t, out=out, plan=True, **opts)
        assert not out.exists()


@pytest.mark.parametrize("field", ["archive", "revision", "public_manifest", "manifest"])
def test_guide_rejects_missing_or_reused_hashes(field):
    doc = guide.read()
    item = doc["editions"]["repairs"]
    other = dict(
        archive="revision",
        revision="archive",
        public_manifest="manifest",
        manifest="public_manifest",
    )
    item[field] = item[other[field]]
    with pytest.raises(ValueError):
        guide.validate(doc)
