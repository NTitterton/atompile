"""Check immutable public references and the no-network verified restore path."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from atompile.fetch import digest


@pytest.fixture
def installer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("download_v1")


def test_archives_releases_and_licenses(installer):
    ready, expected = installer.inventory()
    assert ready.keys() == expected.keys() and len(ready) == 12
    assert sum(r["files"] for r in expected.values()) == 5469
    assert sum(r["bytes"] for r in expected.values()) == 47454156308
    for k, v in ready.items():
        assert v["archive"] != v["revision"] and v["manifest"] != expected[k]["sha256"]
        assert v["bytes"] > expected[k]["bytes"]
    credits = json.loads(Path("sources/catalog.json").read_bytes())
    assert all(c["credit"] and c["origin"] for c in credits)
    assert set(c["license"] for c in credits) == {"cc-by-4.0", "mit", "cc0-1.0"}


def test_atomic_restore(installer, tmp_path, monkeypatch):
    archive = "1" * 40
    original = tmp_path / "manifest.json"
    data = b"example"
    payload = tmp_path / "README.md"
    payload.write_bytes(data)
    original.write_text(
        json.dumps(
            {
                "counts": {"a": 1},
                "files": {"payload": {"bytes": len(data), "sha256": digest(payload)}},
                "readme_sha256": digest(payload),
            }
        )
    )
    item = dict(sha256=digest(original), files=3, bytes=original.stat().st_size + 2 * len(data))
    record = dict(archive=archive, repo_id="nicktitterton/atompile", repo_type="dataset")
    monkeypatch.setattr(
        installer, "inventory", lambda: ({"preferences": record}, {"preferences": item})
    )
    logs = []

    def fake(repo_id, **kw):
        logs.append(repo_id)
        assert kw["revision"] == archive and kw["token"] is False
        scratch = Path(kw["local_dir"])
        (scratch / ".cache").mkdir(exist_ok=True, parents=True)
        (scratch / "README.md").write_bytes(data)
        (scratch / "manifest.json").write_bytes(original.read_bytes())
        (scratch / "payload").write_bytes(data if len(logs) > 1 else b"wrong")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fake))
    root = tmp_path / "v1"
    with pytest.raises(ValueError):
        installer.obtain("preferences", root)
    assert not (root / "preferences").exists()
    stored = installer.obtain("preferences", root)
    assert stored["files"] == 3
    assert installer.obtain("preferences", root) == stored and len(logs) == 2
    assert not (root / "preferences" / ".cache").exists()
    (root / "preferences" / "payload").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        installer.obtain("preferences", root)
    assert len(logs) == 2


@pytest.mark.parametrize("model", [False, True])
def test_only_license_and_card_may_change(installer, monkeypatch, model):
    import copy

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    audit = importlib.import_module("check_hub_v1")
    ref = dict(repo_type="model" if model else "dataset")
    old = dict(files={"data": {"sha256": "abc", "bytes": 123}})
    lic = "LICENSE" if model else "LICENSE.md"
    if model:
        old["files"]["README.md"] = dict(sha256="d")
    else:
        old["readme_sha256"] = "d"
        old["counts"] = {"frames": 100}
    new = copy.deepcopy(old)
    new["files"][lic] = dict(sha256="l")
    a = {k: SimpleNamespace(blob_id=k, size=100) for k in ("data", "README.md", "manifest.json")}
    b = copy.deepcopy(a)
    b[lic] = SimpleNamespace(blob_id="l", size=12)
    b["README.md"].blob_id = "e"
    assert audit.compare(ref, old, new, a, b) == lic
    with pytest.raises(ValueError):
        audit.compare(ref, old, new, a, a)
    with pytest.raises(ValueError):
        audit.compare(ref, old, dict(new, counts={"frames": 5}), a, b)
    b["data"].blob_id = "bad"
    with pytest.raises(ValueError):
        audit.compare(ref, old, new, a, b)


def test_hub_examples_share_a_row_check(installer, monkeypatch, tmp_path):
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    probe = importlib.import_module("sample_v1")
    ready, expected = installer.inventory()
    assert set(probe.SAMPLES) == {k for k, v in expected.items() if v["kind"] == "dataset"}
    branch = ready["preferences"]
    example = [{"id": i, "coords": [1.0, 2.0, 3.0]} for i in range(4)]
    raw = json.dumps(example[:3], sort_keys=True, separators=(",", ":")).encode()
    folder = tmp_path / "preferences/data/assembly/train"
    folder.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(example), folder / "assembly-0000.parquet", row_group_size=2
    )
    monkeypatch.setitem(
        probe.SAMPLES, "preferences", ("assembly", "train", hashlib.sha256(raw).hexdigest())
    )

    class Hub:
        def __init__(self, token):
            assert token is False

        def open(self, path, *, mode, revision, block_size):
            assert (
                path == "datasets/nicktitterton/atompile/data/assembly/train/assembly-0000.parquet"
            )
            assert revision == branch["revision"] and mode == "rb" and block_size > 0
            return (folder / "assembly-0000.parquet").open("rb")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfFileSystem=Hub))

    assert probe.sample("preferences", tmp_path) == probe.sample("preferences") == example[:3]
    example[1]["coords"][-1] = 3.5
    pq.write_table(pa.Table.from_pylist(example), folder / "assembly-0000.parquet")
    with pytest.raises(ValueError, match="Unexpected v1 rows"):
        probe.sample("preferences")


def test_published_revision_receipts(installer):
    receipt = json.loads(Path("reports/hub-verification.json").read_bytes())
    assert receipt["registry"] == digest(installer.HUB)
    assert receipt["script"] == digest(Path("scripts/check_hub_v1.py"))
    ready, expected = installer.inventory()
    assert receipt["checks"].keys() == ready.keys()
    for name, check in receipt["checks"].items():
        assert check["archive"] == ready[name]["archive"]
        assert check["public"] == ready[name]["revision"]
        assert check["manifest"] == expected[name]["sha256"]
        assert check["bytes"] == expected[name]["bytes"]
        assert check["git"] + check["lfs"] + 1 == check["files"] == expected[name]["files"]
        assert check["license_file"] == (
            "LICENSE" if expected[name]["kind"] == "adapter" else "LICENSE.md"
        )


def test_require_all_editions_and_pins(installer, tmp_path, monkeypatch):
    original = installer.HUB.read_bytes()
    path = tmp_path / "revisions.json"
    monkeypatch.setattr(installer, "HUB", path)
    for key in ("branch", "archive", "files", "bytes", "repo_id", "index", "absent"):
        mutated = json.loads(original)
        row = mutated["snapshots"]["atompile"]
        if key == "index":
            mutated[key] = "0" * 64
        elif key == "absent":
            del mutated["snapshots"]["atompile"]
        else:
            row[key] = row["revision"] if key == "archive" else 0
        path.write_text(json.dumps(mutated))
        with pytest.raises(ValueError):
            installer.inventory()
