import importlib
import json
from pathlib import Path

import pytest

from atompile import cli, integrity
from atompile.fetch import atomic_json, digest


def snapshot(root, *, edition=None, parent=None, adapter=False):
    root.mkdir(parents=True)
    names = ["adapter_config.json", "adapter_model.safetensors"] if adapter else ["data/a/file"]
    (root / "README.md").write_text(root.name)
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"test")
    if adapter:
        names.append("README.md")
        meta = dict(format="nanollm-lora-v1")
    else:
        meta = dict(counts={"a": {"test": 1}}, readme_sha256=digest(root / "README.md"))
    if edition:
        atomic_json(root / integrity.RECIPE, dict(parent=parent, version=edition))
        names.append(integrity.RECIPE)
    meta["files"] = {
        k: dict(bytes=(root / k).stat().st_size, sha256=digest(root / k)) for k in names
    }
    atomic_json(root / "manifest.json", meta)
    return digest(root / "manifest.json")


@pytest.mark.parametrize("adapter", [False, True])
def test_pin(tmp_path, adapter, capsys):
    root = tmp_path / "renamed"
    pin = snapshot(root, adapter=adapter)
    with pytest.raises(ValueError, match="trusted"):
        integrity.verify(root)
    with pytest.raises(ValueError, match="manifest SHA"):
        integrity.verify(root, sha256="dead")
    cli.run(cli.parser().parse_args(["verify", str(root), "--sha256", pin]))
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == ("adapter" if adapter else "dataset")
    assert result["sha256"] == pin
    assert result["files"] == (4 if adapter else 3)
    assert result["bytes"] == sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    (root / "README.md").write_text("changed")
    with pytest.raises(ValueError, match="README.md"):
        integrity.verify(root, sha256=pin)


@pytest.mark.parametrize("change", ["extra", "missing", "symlink", "short", "tamper", "traversal"])
def test_changed_files(tmp_path, change):
    root = tmp_path / "dataset"
    pin = snapshot(root)
    data = root / "data/a/file"
    if change == "extra":
        (root / ".ignored").write_text("x")
    elif change == "missing":
        data.unlink()
    elif change == "symlink":
        data.rename(tmp_path / "moved")
        data.symlink_to(tmp_path / "moved")
    elif change == "traversal":
        manifest = root / "manifest.json"
        info = json.loads(manifest.read_bytes())
        info["files"]["../elsewhere"] = info["files"].pop("data/a/file")
        atomic_json(manifest, info)
        pin = digest(manifest)
    else:
        data.write_bytes(b"" if change == "short" else b"TEST")
    with pytest.raises(ValueError, match="snapshot file|unpacked"):
        integrity.verify(root, sha256=pin)


def test_all_products(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = importlib.import_module("index_snapshots")
    home = tmp_path / "v1"
    reports = tmp_path / "reports"
    parent = snapshot(home / "atompile")
    models = {}
    for task in module.ADAPTERS:
        name = "nanollm" if task == "placement" else f"nanollm-{task}"
        models[task] = dict(sha256=snapshot(home / name, adapter=True))
    for edition, name in integrity.EDITIONS.items():
        pin = snapshot(home / name, edition=edition, parent=parent)
        report = integrity.verify(home / name, sha256=pin)
        atomic_json(reports / f"{name}.json", report)
    bundle = dict(
        format="nanollm-bundle-v1",
        base="base",
        revision="revision",
        dataset=dict(sha256=parent),
        models=models,
    )
    atomic_json(reports / "v1.json", bundle)
    summary = module.index(home, reports)
    assert len(summary["snapshots"]) == 12 and summary["files"] == 47
    index = reports / "snapshots.json"
    atomic_json(index, summary)
    cli.run(cli.parser().parse_args(["verify", str(home), "--all", "--index", str(index)]))
    checked = json.loads(capsys.readouterr().out)
    assert checked == {k: summary[k] for k in ("snapshots", "bytes", "files")}
    with monkeypatch.context() as context:
        context.setattr(cli, "SNAPSHOTS", index)
        cli.run(cli.parser().parse_args(["verify", str(home), "--all", "--v1"]))
        assert json.loads(capsys.readouterr().out) == checked
        cli.run(cli.parser().parse_args(["verify", str(home / "nanollm"), "--v1"]))
        assert json.loads(capsys.readouterr().out) == dict(
            summary["snapshots"]["nanollm"], name="nanollm"
        )
        for option, value in (("--sha256", parent), ("--index", str(index))):
            with pytest.raises(SystemExit):
                cli.parser().parse_args(["verify", str(home), "--v1", option, value])
    with pytest.raises(ValueError, match="--index"):
        cli.run(cli.parser().parse_args(["verify", str(home), "--all", "--sha256", parent]))
    atomic_json(index, dict(summary, bytes=summary["bytes"] + 1))
    with pytest.raises(ValueError, match="totals"):
        integrity.verify_all(home, index=index)
    wrong = dict(summary["snapshots"])
    wrong["../sft"] = wrong.pop("sft")
    atomic_json(index, dict(summary, snapshots=wrong))
    with pytest.raises(ValueError, match="exactly"):
        integrity.verify_all(home, index=index)
    wrong = dict(summary["snapshots"], machines=summary["snapshots"]["sft"])
    atomic_json(index, dict(summary, snapshots=wrong))
    with pytest.raises(ValueError, match="uniquely"):
        integrity.verify_all(home, index=index)
    atomic_json(index, summary)
    copy = home / "separate"
    (home / "sft").rename(copy)
    assert integrity.verify(copy, index=index)["name"] == "sft"
    with pytest.raises(ValueError, match="directory sft"):
        integrity.verify_all(home, index=index)
    (home / "sft").symlink_to(copy, target_is_directory=True)
    with pytest.raises(ValueError, match="linked"):
        integrity.verify_all(home, index=index)
    (home / "sft").unlink()
    disk = tmp_path / "extra"
    disk.mkdir()
    copy.rename(disk / "sft")
    cli.run(
        cli.parser().parse_args(
            ["verify", str(home), "--all", "--index", str(index), "--also", str(disk)]
        )
    )
    assert json.loads(capsys.readouterr().out) == checked
    with pytest.raises(ValueError, match="requires --all"):
        cli.run(
            cli.parser().parse_args(
                ["verify", str(home), "--index", str(index), "--also", str(disk)]
            )
        )
    (disk / "sft").rename(home / "sft")
    summary["snapshots"]["carbon"]["parent"] = "bad"
    atomic_json(index, summary)
    with pytest.raises(ValueError, match="differs"):
        integrity.verify(home / "carbon", index=index)
    summary["snapshots"]["other"] = summary["snapshots"]["sft"]
    atomic_json(index, summary)
    with pytest.raises(ValueError, match="unique"):
        integrity.verify(home / "sft", index=index)
    report["parent"] = "another build"
    atomic_json(reports / f"{name}.json", report)
    with pytest.raises(ValueError, match="parent"):
        module.index(home, reports)


def test_compact_replay_requires_the_correct_adapter_and_parent(tmp_path):
    import runpy

    indexed = runpy.run_path("scripts/replay_examples.py")["indexed"]
    parent = snapshot(tmp_path / "atompile")
    machines = tmp_path / "machines"
    placement = tmp_path / "nanollm"
    mpin = snapshot(machines, edition="machines-v1", parent=parent)
    apin = snapshot(placement, adapter=True)
    entries = {
        "atompile": integrity.verify(tmp_path / "atompile", sha256=parent),
        "machines": integrity.verify(machines, sha256=mpin),
        "nanollm": integrity.verify(placement, sha256=apin),
    }
    index = tmp_path / "index.json"
    atomic_json(index, dict(format=integrity.FORMAT, snapshots=entries))
    models = {"placement": placement}
    assert indexed(machines, models, index) == (mpin, {"placement": apin}, digest(index))
    assert indexed(tmp_path / "atompile", models, index)[0] == parent
    with pytest.raises(ValueError, match="Wrong indexed adapter"):
        indexed(machines, {"force": placement}, index)
    entries["atompile"]["sha256"] = "0" * 64
    atomic_json(index, dict(format=integrity.FORMAT, snapshots=entries))
    with pytest.raises(ValueError, match="parent"):
        indexed(machines, models, index)


def test_replay_loads_without_training_dependencies():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, runpy\n"
            "sys.path.insert(0, 'src')\n"
            "sys.modules['torch'] = sys.modules['transformers'] = None\n"
            "from nanollm.synthesis import design\n"
            "from nanollm.library import design, motor_deploy\n"
            "from nanollm.revision import design, pipeline\n"
            "from nanollm.transmission import commission_design\n"
            "runpy.run_path('scripts/replay_examples.py')\n",
        ],
        check=True,
    )


def test_separate_experiment_index(tmp_path, capsys):
    root = tmp_path / "experiments"
    members = {}
    for name in integrity.SUPPLEMENTS:
        d = root / name
        members[name] = integrity.verify(d, sha256=snapshot(d))
    for name, study in integrity.HEADS.items():
        d = root / name
        d.mkdir()
        files = {}
        for k in integrity.head_files(study):
            f = d / k
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(name.encode())
            files[k] = dict(bytes=f.stat().st_size, sha256=digest(f))
        manifest = d / "manifest.json"
        atomic_json(manifest, dict(experiment=study, files=files))
        members[name] = integrity.verify(d, sha256=digest(manifest))
        assert members[name]["experiment"] == study and members[name]["kind"] == "adapter"
    reference = dict(
        format=integrity.EXPERIMENTS,
        snapshots=members,
        files=sum(v["files"] for v in members.values()),
        bytes=sum(v["bytes"] for v in members.values()),
    )
    index = tmp_path / "index.json"
    atomic_json(index, reference)
    cli.run(cli.parser().parse_args(["verify", str(root), "--all", "--index", str(index)]))
    result = json.loads(capsys.readouterr().out)
    assert result["files"] == 3 * len(integrity.SUPPLEMENTS) + sum(
        len(integrity.head_files(study)) + 1 for study in integrity.HEADS.values()
    )
    assert result["snapshots"] == members
    assert integrity.verify(root / "cycle-head", index=index)["name"] == "cycle-head"
    atomic_json(index, dict(reference, format=integrity.FORMAT))
    with pytest.raises(ValueError, match="exactly"):
        integrity.verify_all(root, index=index)
    swapped = dict(members)
    swapped["../placement-head"] = swapped.pop("placement-head")
    atomic_json(index, dict(reference, snapshots=swapped))
    expected = f"exactly {len(integrity.SUPPLEMENTS)} research datasets"
    with pytest.raises(ValueError, match=expected):
        integrity.verify_all(root, index=index)
    atomic_json(index, reference)
    player = root / "shim-players/2731504/league/adapter_model.safetensors"
    contents = player.read_bytes()
    player.write_bytes(b"x" * len(contents))
    with pytest.raises(ValueError, match="2731504/league"):
        integrity.verify_all(root, index=index)
    player.write_bytes(contents)
    (root / "cycle-head/selection.json").write_text("other")
    with pytest.raises(ValueError, match="selection"):
        integrity.verify_all(root, index=index)
    path = root / "placement-head/manifest.json"
    entry = json.loads(path.read_bytes())
    entry["files"].pop("example.json")
    atomic_json(path, entry)
    with pytest.raises(ValueError, match="experimental"):
        integrity.verify(path.parent, sha256=digest(path))


def test_controls_belong_to_only_one_study(tmp_path, monkeypatch):
    monkeypatch.setitem(integrity.HEADS, "full-head", integrity.FULL_HEAD)
    files = {}
    for key in integrity.head_files(integrity.FULL_HEAD):
        path = tmp_path / key
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(key.encode())
        files[key] = dict(bytes=path.stat().st_size, sha256=digest(path))
    manifest = tmp_path / "manifest.json"

    def read(study):
        atomic_json(manifest, dict(experiment=study, files=files))
        return integrity.verify(tmp_path, sha256=digest(manifest))

    assert read(integrity.FULL_HEAD)["files"] == 12
    with pytest.raises(ValueError, match="experimental"):
        read(integrity.HEADS["placement-head"])
    target = "controls/turn-cycles-heads.safetensors"
    (tmp_path / target).write_bytes(b"changed")
    with pytest.raises(ValueError, match="turn-cycles"):
        read(integrity.FULL_HEAD)
    files.pop(target)
    (tmp_path / target).unlink()
    with pytest.raises(ValueError, match="experimental"):
        read(integrity.FULL_HEAD)
