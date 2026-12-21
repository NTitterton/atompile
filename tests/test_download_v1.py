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
    assert set(expected) - set(ready) <= {"atompile"}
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
