"""The public research branches have their own receipts and leave v1 intact."""

import importlib
import json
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
    if not all((supplements.DEFAULT / k / "manifest.json").exists() for k in integrity.SUPPLEMENTS):
        pytest.skip("Optional local experiment data")
    options, original = supplements.inventory()
    for name, r in options.items():
        folder = supplements.DEFAULT / name
        if not folder.exists():
            pytest.skip("Optional experimental adapters")
        assert (
            supplements.hub.restore(name, supplements.DEFAULT, r, original[name], workers=1)
            == original[name]
        )
