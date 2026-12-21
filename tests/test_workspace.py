import json

import pytest

from atompile.fetch import atomic_json, digest
from atompile.workspace import mapping, restore


def demo(source):
    paths = mapping(["bearing"], ["train"])
    for key in paths:
        path = source / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(key)
    for role in ["play", "train"]:
        atomic_json(
            source / f"provenance/briefs/bearing-{role}.json",
            dict(sha256=digest(source / f"data/design/{role}/bearing.parquet")),
        )
    files = {k: dict(bytes=(source / k).stat().st_size, sha256=digest(source / k)) for k in paths}
    atomic_json(source / "manifest.json", dict(files=files))
    return digest(source / "manifest.json")


def test_portable_workspace_integrity_and_isolation(tmp_path):
    src = tmp_path / "snapshot"
    dest = tmp_path / "demo"
    signature = demo(src)
    with pytest.raises(ValueError, match="manifest"):
        restore(src, dest, ["bearing"], ["train"], sha256="bad")
    result = restore(src, dest, ["bearing"], ["train"], sha256=signature)
    assert result["files"] == 8 and result["manifest_sha256"] == signature
    train = dest / ".local/trial/bearing/train.parquet"
    assert train.read_text() == "data/design/train/bearing.parquet"
    assert not train.with_name("test.parquet").exists()
    assert (dest / "artifacts/atompile/bearings/train.parquet").exists()
    with pytest.raises(FileExistsError):
        restore(src, dest, ["bearing"], ["train"])
    source = src / "data/design/train/bearing.parquet"
    source.write_text(source.read_text().replace("bearing", "invalid"))
    assert train.read_text() == "data/design/train/bearing.parquet"
    with pytest.raises(ValueError, match="Changed"):
        restore(src, tmp_path / "other", ["bearing"], ["train"])
    assert not (tmp_path / "other").exists()


def test_release_mapping_includes_simulations_and_named_splits():
    mapping_all = mapping(["gear", "drive", "science"], ["test"])
    assert "data/gear_moving/test/S16-S32-k3.parquet" in mapping_all
    assert "data/gear_loads/test/S16-S32-k3.parquet" in mapping_all
    assert "data/gear_fields/test/S16-S32-k3.parquet" not in mapping_all
    assert not any("trial_science/test" in x for x in mapping_all)
    assert "data/continuation_science/test/test.parquet" in mapping_all
    with pytest.raises(ValueError):
        mapping(["../../machine"], ["test"])
    with pytest.raises(ValueError):
        mapping(["science"], ["../validation"])


def test_workspace_refuses_mixed_release_tables(tmp_path):
    root = tmp_path / "snapshot"
    demo(root)
    record = root / "provenance/briefs/bearing-train.json"
    atomic_json(record, dict(sha256="0" * 64))
    info = json.loads((root / "manifest.json").read_bytes())
    info["files"]["provenance/briefs/bearing-train.json"]["sha256"] = digest(record)
    atomic_json(root / "manifest.json", info)
    with pytest.raises(ValueError, match="Mismatched"):
        restore(root, tmp_path / "bad", ["bearing"], ["train"])


def test_joint_contexts_follow_saved_observations_without_importing_new_locks(tmp_path):
    from nanollm.gears.tournament import fingerprint

    root = tmp_path / "assembly"
    cfg = dict(version="one")
    q = root / "provenance/assembly-inputs"
    plan = mapping(["assembly"], ["train", "validation", "test"])
    for key in plan:
        file = root / key
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(key)
    atomic_json(q / "config.json", cfg)
    atomic_json(q / "locked.json", {"original": True})
    for role in ["supervision", "play", "validation", "test"]:
        atomic_json(
            q / (role + ".json"),
            dict(
                role=role,
                sha256=digest(q / (role + ".parquet")),
                settings=fingerprint(cfg),
                lock=digest(q / "locked.json") if role == "test" else None,
                receipt=dict(reference=digest(root / "data/cad/reference/reference.parquet")),
            ),
        )

    def index():
        entries = {k: dict(bytes=(root / k).stat().st_size, sha256=digest(root / k)) for k in plan}
        atomic_json(root / "manifest.json", dict(files=entries))

    index()
    output = tmp_path / "study"
    restore(root, output, ["assembly"])
    assert (output / "runs/synthesis/questions/supervision.parquet").is_file()
    assert (output / "runs/synthesis/questions/play.parquet").is_file()
    assert (output / "runs/original-evaluation/questions/test.parquet").is_file()
    assert not (output / "runs/synthesis/locked.json").exists()
    assert not (output / "runs/synthesis/questions/test.parquet").exists()
    (q / "locked.json").write_text("{}")
    index()
    restore(root, tmp_path / "restricted", ["assembly"], ["train"])
    with pytest.raises(ValueError, match="Unmatched"):
        restore(root, tmp_path / "wrong", ["assembly"])
