"""Public partial restores should require neither the parent dataset nor a Hub token."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("download_tables")


def test_only_dataset_editions(module):
    entries = module.releases()
    assert {
        "atompile",
        "carbon",
        "sft",
        "preferences",
        "machines",
        "cycle-inputs",
    } <= entries.keys()
    for ref, sha in entries.values():
        assert ref["repo_id"] == "nicktitterton/atompile"
        assert len(sha) == 64 and sha != ref["manifest"]


@pytest.fixture
def fake(module, monkeypatch, request):
    paths = {}
    data = {}
    for i in range(3):
        out = pa.BufferOutputStream()
        pq.write_table(pa.table({"id": [i * 2, i * 2 + 1]}), out)
        key = f"data/info/test/{i}.parquet"
        data[key] = out.getvalue().to_pybytes()
        paths[key] = dict(rows=2, split="test", config="info")
    data["provenance/catalog.json"] = b"[]"
    if getattr(request, "param", None) == "repairs":
        data["provenance/rivals.json"] = b'{"design": {}}'
        data["provenance/layout.json"] = b'{"axes": []}'
        data["provenance/selection.json"] = b'{"held_out": true}'
    for key, b in data.items():
        paths.setdefault(key, {}).update(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    meta = dict(files=paths, counts={"info": {"test": 6}})
    raw = json.dumps(meta).encode()
    data["LICENSE.md"] = b"notice"
    paths["LICENSE.md"] = dict(bytes=6, sha256=hashlib.sha256(data["LICENSE.md"]).hexdigest())
    public = json.dumps(meta).encode()
    ref = dict(
        repo_id="nicktitterton/atompile",
        revision="new",
        archive="archive",
        manifest=hashlib.sha256(public).hexdigest(),
    )
    monkeypatch.setattr(
        module, "releases", lambda: {"atompile": (ref, hashlib.sha256(raw).hexdigest())}
    )
    calls = []

    def download(*, repo_id, repo_type, filename, revision, local_dir, token):
        assert repo_id == "nicktitterton/atompile" and repo_type == "dataset" and token is False
        calls.append((revision, filename))
        place = Path(local_dir) / filename
        place.parent.mkdir(parents=True, exist_ok=True)
        if filename == "manifest.json":
            place.write_bytes(public if revision == "new" else raw)
        else:
            assert revision == "new"
            place.write_bytes(data[filename])
        return str(place)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    return data, calls


def test_slice_crosses_shards_without_unrelated_payload(module, tmp_path, fake):
    _, calls = fake
    opts = dict(out=tmp_path, tables=[("info", "test")], offset=1, take=2)
    r = module.obtain("atompile", **opts, plan=True)
    assert calls == [("new", "manifest.json"), ("archive", "manifest.json")]
    assert r["tables"][0]["stored_rows"] == 4
    assert r["tables"][0]["selected_rows"] == 2
    assert r.pop("missing_bytes") > 0
    with pytest.raises(ValueError):
        module.obtain("atompile", **opts, verify=True)
    assert module.obtain("atompile", **opts) == r
    assert r["files"] == len(calls) == 6
    assert module.obtain("atompile", **opts, verify=True) == r
    assert module.obtain("atompile", **opts) == r and len(calls) == 6
    d = tmp_path / "atompile"
    assert not (d / "data/info/test/2.parquet").exists()
    assert (d / "LICENSE.md").read_bytes() == b"notice"
    assert sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) == r["bytes"]
    reader = module.Snapshot(d, sha256=r["manifest"])
    assert [
        v["id"] for b in reader.batches("info", "test", offset=1, take=2) for v in b.to_pylist()
    ] == [1, 2]
    assert module.obtain("atompile", out=tmp_path, tables=opts["tables"])["files"] == 7
    assert len(calls) == 7


def test_wrong_bytes_are_never_installed_or_overwritten(module, tmp_path, fake):
    data, calls = fake
    opts = dict(out=tmp_path, tables=[("info", "test")], take=1)
    key = "data/info/test/0.parquet"
    saved = data[key]
    data[key] = b"bad"
    dest = tmp_path / "atompile" / key
    with pytest.raises(ValueError, match="Wrong file"):
        module.obtain("atompile", **opts)
    assert not dest.exists()
    data[key] = saved
    module.obtain("atompile", **opts)
    dest.write_bytes(b"other")
    count = len(calls)
    with pytest.raises(ValueError, match="Wrong file"):
        module.obtain("atompile", **opts)
    assert dest.read_bytes() == b"other" and len(calls) == count


def test_no_escape_or_overwriting_full_snapshot(module, tmp_path):
    (tmp_path / "atompile").mkdir()
    (tmp_path / "atompile" / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="separate"):
        module.obtain("atompile", out=tmp_path, rotors=True)
    d = tmp_path / "data"
    d.symlink_to(tmp_path / "original")
    for name in ("../home", "/home", "data/a", "./x", "a//b", "data"):
        with pytest.raises(ValueError):
            module.path_for(tmp_path.resolve(), name)
    with pytest.raises(ValueError):
        module.choose(None, [("x", "a"), ("y", "b")], 0, 1, False)


@pytest.mark.parametrize("fake", ["repairs"], indirect=True)
def test_repair_tables_include_action_definitions_and_skip_test_choices(module, tmp_path, fake):
    data, calls = fake
    opts = dict(out=tmp_path, tables=[("info", "test")], take=1)
    plan = module.obtain("atompile", **opts, plan=True)
    assert len(calls) == 2
    assert {"provenance/layout.json", "provenance/rivals.json"} <= set(plan["paths"])
    assert "provenance/selection.json" not in plan["paths"]
    assert module.obtain("atompile", **opts) == module.obtain("atompile", **opts, verify=True)
    root = tmp_path / "atompile"
    for name in ("rivals", "layout"):
        key = f"provenance/{name}.json"
        assert (root / key).read_bytes() == data[key]
    assert not (root / "provenance/selection.json").exists()
    (root / "provenance/rivals.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Wrong file"):
        module.obtain("atompile", **opts, verify=True)
