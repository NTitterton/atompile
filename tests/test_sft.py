import json
import runpy
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import ani, sft, tasks
from atompile.fetch import atomic_json, digest
from atompile.release import Package

verify = runpy.run_path("scripts/check_release.py")["verify_files"]
GROUP = next(
    f"composition/C{i}" for i in range(1, 30) if tasks.split_for(f"composition/C{i}") == "train"
)


def sample(**edits):
    q = tasks.Example(
        "train", GROUP, "angle", "example", "doc", (1,), "Select A or B", ("A", "B"), "A"
    )
    return replace(q, **edits)


def test_corrected_only():
    ex = sample(task="force", source="ani2x", details='{"target_force_ev_a":[0,1,0]}')
    with pytest.raises(ValueError, match="alignment"):
        sft.single(ex, "science")
    revised = replace(
        ex, details=json.dumps(dict(reference_doi=ani.PAPER.version, reference_center=11))
    )
    row = sft.single(revised, "science")
    assert row["prompt"] == [{"role": "user", "content": revised.prompt}]
    assert row["completion"] == [{"role": "assistant", "content": "A"}]
    assert "details" not in row
    for change in (
        dict(split="test"),
        dict(split="validation"),
        dict(group="any"),
        dict(task="drive"),
    ):
        with pytest.raises(ValueError):
            sft.single(sample(**change), "science")
    with pytest.raises(ValueError, match="local force"):
        sft.single(replace(revised, task="force_local"), "local_forces")


def test_explicit_cut_mapping_does_not_read_cache_answer():
    assembly = dict(
        id="parent",
        task="assembly",
        split="train",
        group="assembly/S16-S8",
        prompt="Edit both rotors",
        target=["001", "100", "206", "301", "404"],
        legal_codes=[["000", "001"], ["100"], ["206"], ["301"], ["404"]],
    )
    legend = sft.cuts_for(
        [
            dict(part=part, edit=k, operations=ops)
            for part, k, ops in [
                ("S16", 0, []),
                ("S8", 0, []),
                ("S16", 1, ["flank+"]),
            ]
        ]
    )
    out = sft.machine(assembly, legend)
    assert out["completion"][0]["content"] == "001 100 206 301 404"
    assert "000=intact 001=flank+" in out["prompt"][0]["content"]
    assert "100=intact" in out["prompt"][0]["content"]
    assert "001 100 206 301 404" not in out["prompt"][0]["content"]
    with pytest.raises(ValueError):
        sft.machine(dict(assembly, target=None), legend)
    with pytest.raises(ValueError):
        sft.cuts_for([dict(part="S16", edit=0, operations=["<|role|>"])])


def test_revision_must_link_to_the_original_training_request():
    q = sample(
        task="drive_revision",
        actions=("001", "002"),
        answer="002",
        details='{"parent":"drive","codes":["000"]}',
    )
    assert sft.single(q, "revisions", {"drive"})["completion"][0]["content"] == "002"
    with pytest.raises(ValueError):
        sft.single(q, "revisions", {"different"})
    with pytest.raises(ValueError):
        sft.single(replace(q, details='{"parent":"drive","codes":["002"]}'), "revisions", {"drive"})


def source(tmp_path, rows):
    package = Package(tmp_path / "source")
    f = tmp_path / "sample.parquet"
    pq.write_table(pa.Table.from_pylist([q.row() for q in rows], schema=tasks.SCHEMA), f)
    package.table("tasks_aligned", "train", f)
    path = tmp_path / "metadata.json"
    atomic_json(path, {})
    for k in (
        "provenance/catalog.json",
        "provenance/ani_force_labels.json",
        "provenance/Diamond_Machine_Parts.LICENSE",
    ):
        package.add(path, k)
    atomic_json(
        path,
        dict(
            corrections=package.files["provenance/ani_force_labels.json"]["sha256"],
            counts={"train": {"retained": len(rows)}},
        ),
    )
    package.add(path, "provenance/tasks_aligned.json")
    card = tmp_path / "template.md"
    card.write_text("{{COUNTS}}")
    package.finish(card, "fixture", "tasks_aligned", {})
    return package.path


def test_roundtrip_stream_and_source_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "CHUNK", 1)
    root = source(tmp_path, [sample(), sample(prompt="Choose B", answer="B")])
    receipt = digest(root / "manifest.json")
    dest = tmp_path / "sft"
    info = sft.build(root, dest, sha256=receipt, families=["science"])
    assert info["rows"] == 2 and info["parent"] == receipt
    assert info["counts"] == {"science": {"train": 2}}
    assert verify(dest, info["sha256"])["counts"] == info["counts"]
    inputs = json.loads((dest / "provenance/edition.json").read_bytes())["inputs"]
    assert "data/tasks_aligned/train/sample.parquet" in inputs
    assert not any("test" in k or "play" in k for k in inputs)
    with pytest.raises(FileExistsError):
        sft.build(root, dest, families=["science"])
    with pytest.raises(ValueError, match="parent manifest"):
        sft.build(root, tmp_path / "next", sha256="0" * 64, families=["science"])
    (root / "data/tasks_aligned/train/sample.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Unverified"):
        sft.build(root, tmp_path / "next", families=["science"])
    assert not (tmp_path / "next").exists()
    assert verify(dest, info["sha256"])["counts"] == info["counts"]


def test_duplicate_training_prompt_rolls_back(tmp_path):
    root = source(tmp_path, [sample(), sample(answer="B")])
    with pytest.raises(ValueError, match="Repeated"):
        sft.build(root, tmp_path / "next", families=["science"])
    assert not (tmp_path / "next").exists()
