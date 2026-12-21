import json
import runpy

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import assemblies, curriculum, machines, workspace
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.tasks import Example
from nanollm.gears.tournament import fingerprint

verify_files = runpy.run_path("scripts/check_release.py")["verify_files"]


def sample(task, split):
    family = "train" if split == "play" else split
    options = ("000", "001")
    details = "{}"
    group = task + "/" + family
    if task == "assembly_context":
        options = tuple(f"{index}0{value}" for index in range(5) for value in range(2))
        group = "assembly/S8-S8"
        details = json.dumps(
            dict(
                request={"window": {"pair": "S8-S8"}, "case": split},
                role="supervision" if split == "train" else split,
                program=[1, 1, 0, 0, 1] if split == "train" else None,
            )
        )
    return Example(family, group, task, "demo", "", (), task + " " + split, options, "000", details)


def reference(option, split):
    return dict(
        request_id=fingerprint(json.loads(option.details)["request"]),
        pair="S8-S8",
        prompt=option.prompt,
        split=split,
        legal_codes=[list(option.actions[i : i + 2]) for i in range(0, 10, 2)],
        target=["001", "101", "200", "300", "401"] if split == "train" else None,
    )


def test_target_source_and_menu_order():
    ex = sample("assembly_context", "train")
    r = reference(ex, "train")
    out = machines.encode(ex, "train", r)
    assert out["target"] == r["target"]
    assert out["target"][0] != ex.answer
    assert len(out["legal_codes"]) == 5
    for change in (
        {"target": None},
        {"target": ["000"] * 5},
        {"request_id": "other"},
        {"prompt": "different"},
        {"legal_codes": list(reversed(r["legal_codes"]))},
    ):
        with pytest.raises(ValueError):
            machines.encode(ex, "train", r | change)
    for name in ["test", "play", "validation"]:
        ex = sample("assembly_context", name)
        r = reference(ex, name)
        assert machines.encode(ex, name, r)["target"] is None
        with pytest.raises(ValueError):
            machines.encode(ex, name, r | {"target": out["target"]})
        placed = sample("drive", name)
        assert machines.encode(placed, name)["target"] is None
        assert machines.encode(placed, name)["legal_codes"] == [list(placed.actions)]


def test_prompt_partition_checks():
    ex = sample("gear", "test")
    with pytest.raises(ValueError, match="partition"):
        machines.encode(ex, "train")
    row = machines.encode(ex, "test")
    for rows in [[row, row], [row | {"target": ["000"]}]]:
        with pytest.raises(ValueError, match="Repeated"):
            machines.audit(rows, "test", set(), {})
    with pytest.raises(ValueError, match="geometry"):
        machines.audit([row], "test", set(), {ex.group: "train"})


def test_only_selected_machine_inputs():
    keys = set(machines.inputs())
    assert all(
        k in keys
        for k in workspace.mapping(("assembly", "gear", "drive", "bearing"), workspace.SPLITS)
    )
    assert "environment/drive.json.gz" in keys
    assert "data/assembly_parts/reference/assembly_parts-reference.parquet" in keys
    assert "data/interface_scans/diagnostic/interface_scans.parquet" in keys
    assert not any("science/" in k or "data/frames/" in k or "gear_fields" in k for k in keys)


def parent(tmp_path):
    src = tmp_path / "parent"
    pkg = Package(src)
    files = {}
    questions = {}
    for split in machines.SPLITS:
        for task in machines.PLACEMENTS:
            path = tmp_path / task / (split + ".parquet")
            ex = sample(task, split)
            curriculum.write([ex], path)
            meta = path.with_suffix(".json")
            atomic_json(meta, dict(task=task, role=split, count=1, sha256=digest(path)))
            pkg.add(meta, f"provenance/briefs/{task}-{split}.json")
            pkg.table("design", split, path, key=task + ".parquet")
        role = "supervision" if split == "train" else split
        obs = sample("assembly_context", split)
        archive = tmp_path / (role + ".parquet")
        curriculum.write([obs], archive)
        questions[role] = dict(count=1, sha256=digest(archive))
        atomic_json(archive.with_suffix(".json"), questions[role])
        for item in (archive, archive.with_suffix(".json")):
            pkg.add(item, "provenance/assembly-inputs/" + item.name)
        output = tmp_path / f"assembly_prompts-{split}.parquet"
        pq.write_table(
            pa.Table.from_pylist([reference(obs, split)], schema=assemblies.REQUEST), output
        )
        pkg.table("assembly_prompts", split, output)
        files[output.name] = dict(sha256=digest(output))
    atomic_json(tmp_path / "assembly.json", dict(questions=questions, files=files))
    pkg.add(tmp_path / "assembly.json", "provenance/assembly.json")
    keep = sorted(pkg.files)
    atomic_json(tmp_path / "unrelated.json", dict(unrelated=True))
    pkg.add(tmp_path / "unrelated.json", "provenance/unrelated.json")
    atomic_json(src / "manifest.json", {"files": pkg.files})
    return src, keep


def test_machine_dataset_and_failure_atomicity(tmp_path, monkeypatch):
    src, keep = parent(tmp_path)
    monkeypatch.setattr(machines, "inputs", lambda: keep)
    target = tmp_path / "machines"
    sha = digest(src / "manifest.json")
    with pytest.raises(ValueError, match="manifest"):
        machines.build(src, target, sha256="0" * 64)
    with pytest.raises(ValueError, match="outside"):
        machines.build(src, src / "child")
    result = machines.build(src, target, sha256=sha)
    receipt = verify_files(target, result["sha256"])
    assert receipt["counts"]["machine_prompts"] == dict.fromkeys(machines.SPLITS, 4)
    assert "provenance/unrelated.json" not in receipt["files"]
    assert result["bytes"] == sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    text = (target / "README.md").read_text()
    assert (
        sha in text and "{{" not in text and "config_name: machine_prompts\n  default: true" in text
    )
    for split in machines.SPLITS:
        p = target / "data" / machines.PROMPTS / split / (split + ".parquet")
        rows = pq.ParquetFile(p).read().to_pylist()
        assert len(rows) == 4
        assert all(row["split"] == split for row in rows)
        assert [len(r["target"] or []) for r in rows] == (
            [1, 1, 1, 5] if split == "train" else [0] * 4
        )
    with pytest.raises(FileExistsError):
        machines.build(src, target)
    (src / keep[0]).write_bytes(b"corrupt")
    broken = tmp_path / "other"
    with pytest.raises(ValueError):
        machines.build(src, broken, sha256=sha)
    assert not broken.exists()


def test_portable_tables_never_share_writes(tmp_path):
    p = tmp_path / "test.parquet"
    p.write_bytes(b"a" * (2**20 + 1))
    package = Package(tmp_path / "portable", link_large=False)
    package.add(p, p.name)
    assert not (package.path / p.name).samefile(p)
    assert digest(p) == package.files[p.name]["sha256"]
