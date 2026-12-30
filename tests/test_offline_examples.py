"""A tagged machine archive derives from the archived parent. Preserve that lineage."""

import json
import sys
from pathlib import Path

import pytest

from atompile import distribution, integrity, resources
from atompile.fetch import atomic_json, digest
from nanollm import cli
from nanollm import example_replay as replay


def miniature(root, parent=None, *, adapter=False):
    root.mkdir()
    names = (
        ["adapter_config.json", "adapter_model.safetensors", "README.md"] if adapter else ["sample"]
    )
    (root / "README.md").write_text(root.name)
    for name in names:
        (root / name).write_text(name)
    if adapter:
        desc = dict(format="nanollm-lora-v1")
    else:
        desc = dict(counts={"sample": {"test": 1}}, readme_sha256=digest(root / "README.md"))
    if parent:
        names.append(integrity.RECIPE)
        atomic_json(root / integrity.RECIPE, dict(version="machines-v1", parent=parent))
    desc["files"] = {
        name: dict(bytes=(root / name).stat().st_size, sha256=digest(root / name)) for name in names
    }
    atomic_json(root / "manifest.json", desc)
    pin = digest(root / "manifest.json")
    info = integrity.verify(root, sha256=pin)
    return dict(manifest=pin, files=info["files"], bytes=info["bytes"])


def test_release_replay_checks_manifest_size_and_lineage(tmp_path, monkeypatch):
    parent = "a" * 64
    index = tmp_path / "archive.json"
    atomic_json(index, dict(snapshots={"atompile": dict(sha256=parent)}))
    monkeypatch.setattr(resources, "SNAPSHOTS", index)
    rows = {
        "machines": miniature(tmp_path / "machines", parent),
        "atompile": miniature(tmp_path / "full"),
        "nanollm": miniature(tmp_path / "model", adapter=True),
        "nanollm-force": miniature(tmp_path / "foreign"),
    }
    monkeypatch.setattr(distribution, "inventory", lambda: rows)
    models = dict(placement=tmp_path / "model")
    for directory, key in (("full", "atompile"), ("machines", "machines")):
        assert replay.released(tmp_path / directory, models) == (
            rows[key]["manifest"],
            {"placement": rows["nanollm"]["manifest"]},
            distribution.PIN,
        )
    with pytest.raises(ValueError, match="kind or size"):
        replay.released(tmp_path / "machines", {"force": tmp_path / "foreign"})
    with pytest.raises(ValueError, match="manifest"):
        replay.released(tmp_path / "machines", {"force": tmp_path / "model"})
    rows["nanollm"]["bytes"] += 1
    with pytest.raises(ValueError, match="kind or size"):
        replay.released(tmp_path / "machines", models)
    rows["nanollm"]["bytes"] -= 1
    atomic_json(index, dict(snapshots={"atompile": dict(sha256=rows["atompile"]["manifest"])}))
    with pytest.raises(ValueError, match="original Machines parent"):
        replay.released(tmp_path / "machines", models)
    (tmp_path / "model/adapter_model.safetensors").write_text("different")
    with pytest.raises(ValueError, match="Changed snapshot"):
        replay.released(tmp_path / "full", models)


def test_replay_uses_local_paths_without_torch_or_hub(tmp_path, monkeypatch):
    for module in ("torch", "transformers", "huggingface_hub"):
        monkeypatch.setitem(sys.modules, module, None)
    destination = tmp_path / "result"

    def args(*values):
        return cli.parser().parse_args(["replay", str(destination), *values])

    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        cli.run(args("--studies", "placement"))
    assert not destination.exists()
    with pytest.raises(ValueError, match="only once"):
        cli.run(args("--studies", "assembly", "assembly"))
    picked = []
    monkeypatch.setattr(replay, "main", lambda a: picked.append(a))
    cli.run(args())
    cli.run(args("--models", "adapters", "--dataset", "inputs", "--studies", "revision"))
    a, b = picked
    assert a.studies == replay.STUDIES
    assert a.release and a.models == distribution.ROOT and a.dataset == a.models / "machines"
    assert b.release and b.models == Path("adapters") and b.dataset == Path("inputs")
    assert b.studies == ["revision"]


def test_revision_replays_with_placement_as_its_parent(tmp_path, monkeypatch):
    def check(dataset, models):
        assert models == {
            "placement": distribution.ROOT / "nanollm",
            "revision": distribution.ROOT / "nanollm-revision",
        }
        raise ValueError("Inspected inputs")

    monkeypatch.setattr(replay, "released", check)
    args = cli.parser().parse_args(["replay", str(tmp_path / "test"), "--studies", "revision"])
    with pytest.raises(ValueError, match="Inspected inputs"):
        cli.run(args)


def test_reference_replay():
    result = json.loads(Path("reports/release-replay.json").read_bytes())
    rows = distribution.inventory()
    assert result["release_registry_sha256"] == distribution.PIN
    assert result["source"]["manifest_sha256"] == rows["machines"]["manifest"]
    assert result["models"] == {
        k: rows["nanollm" if k == "placement" else "nanollm-" + k]["manifest"]
        for k in replay.STUDIES
    }
    submitted = {key: v["selected"] for key, v in result["cases"].items()}
    assert submitted == {
        "bearing": "100",
        "gear": "200",
        "drive": "301",
        "assembly-1": ["000", "100", "200", "306", "400"],
        "assembly-8": ["000", "100", "200", "306", "400"],
        "assembly-prior": ["053", "159", "200", "306", "400"],
        "library-1": ["060", "159", "200", "303", "400"],
        "library-4": ["048", "113", "201", "306", "402"],
        "motor-1": ["060", "159", "200", "303", "400"],
        "motor-4": ["057", "124", "206", "300", "412"],
        "revision": "441",
        "commission": "021",
        "force": "A",
    }
    assert set(replay.STUDIES) == set(result["models"])
    for key in ("bearing", "gear", "drive"):
        assert result["cases"][key]["recordings"] == [digest(replay.RECORDINGS / (key + ".json"))]
