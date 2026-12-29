"""The public research branches have their own receipts and leave v1 intact."""

import importlib
import json
import os
from pathlib import Path

import pytest

from atompile import integrity
from atompile.fetch import digest


@pytest.fixture
def supplements(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("download_experiments")


def test_experiment_inventory_registered_separately(supplements):
    links, local = supplements.inventory()
    v1, _ = supplements.hub.inventory()
    assert set(local) == set(integrity.HEADS) | set(integrity.SUPPLEMENTS)
    assert set(links) == set(local)
    assert {r["branch"] for r in links.values()}.isdisjoint(r["branch"] for r in v1.values())
    receipt = json.loads(Path("reports/hub-research-check.json").read_bytes())
    assert receipt["script"] == digest(Path(supplements.__file__))
    assert receipt["registry"] == digest(supplements.HUB)
    assert receipt["checks"].keys() == local.keys()
    for name, record in receipt["checks"].items():
        exp = local[name]
        ref = links[name]
        assert record["archive"] == ref["archive"] and record["public"] == ref["revision"]
        assert record["manifest"] == exp["sha256"]
        assert record["files"] == record["lfs"] + record["git"] == exp["files"]
        assert record["bytes"] == exp["bytes"]
        assert record["license_file"] == ("LICENSE" if name in integrity.HEADS else "LICENSE.md")
        assert ref["branch"] == name


def test_reject_branch_substitution(supplements, tmp_path, monkeypatch):
    data = json.loads(supplements.HUB.read_bytes())
    k = "cycle-inputs"
    target = tmp_path / "altered.json"
    monkeypatch.setattr(supplements, "HUB", target)
    original = data["snapshots"][k].copy()
    for field, value in (
        ("branch", "main"),
        ("repo_type", "model"),
        ("repo_id", "other/atompile"),
        ("archive", data["snapshots"]["robust"]["archive"]),
        ("revision", data["snapshots"]["matched"]["revision"]),
        ("manifest", "abcd"),
    ):
        data["snapshots"][k] = {**original, field: value}
        target.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            supplements.inventory()


def test_verify_downloads_when_available(supplements):
    options, original = supplements.inventory()
    extra = [
        Path(d) for d in os.environ.get("ATOMPILE_EXPERIMENTS_EXTRA", "").split(os.pathsep) if d
    ]
    folders = supplements.storage.folders(supplements.DEFAULT, extra)
    if not extra and not all((folders / k / "manifest.json").exists() for k in options):
        pytest.skip("Optional local experiment data")
    # Explicitly supplying more directories requests a full, strictly offline check.
    # Fail on missing or duplicated scientific snapshots before attempting restoration.
    local = {name: folders / name for name in options}
    assert all((f / "manifest.json").is_file() for f in local.values())
    for name, r in options.items():
        assert (
            supplements.hub.restore(name, local[name].parent, r, original[name], workers=1)
            == original[name]
        )


def test_separate_store_never_fetches(supplements, tmp_path, monkeypatch):
    import sys

    a, b = tmp_path / "first", tmp_path / "second"
    a.mkdir()
    (b / "gear").mkdir(parents=True)
    record = {"sha256": "a" * 64, "bytes": 24}
    monkeypatch.setattr(supplements, "inventory", lambda: ({"gear": {}}, {"gear": record}))
    monkeypatch.setattr(
        supplements.hub, "restore", lambda *args, **kw: pytest.fail("Unexpected download")
    )
    checked = []

    def verify(folder, sha256):
        checked.append((folder, sha256))
        return record

    monkeypatch.setattr(integrity, "verify", verify)
    command = ["download_experiments.py", "gear", "--out", str(a), "--also", str(b)]
    monkeypatch.setattr(sys, "argv", command + ["--check-hub", str(b / "receipt.json")])
    with pytest.raises(SystemExit):
        supplements.main()
    monkeypatch.setattr(sys, "argv", command)
    supplements.main()
    assert checked == [(b / "gear", record["sha256"])]
    (b / "gear").rename(b / "other")
    with pytest.raises(ValueError, match="found 0"):
        supplements.main()
