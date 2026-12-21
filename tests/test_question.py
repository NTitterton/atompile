"""A question export must connect its exact input to a recomputed measurement."""

import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_evidence import generate, sample

from atompile import ani, ani_reference, audit, cli, pubchemqc, question, records, tasks
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot


def snapshot(tmp, source="crystal", *, duplicate=False, mislabel=False, swapped=False):
    pkg = Package(tmp / "snapshot")
    lock = "1" * 64
    row = dict(sample(), source=source)
    second = dict(
        row,
        source_row=21,
        positions_angstrom=[[0, 0, 0], [1.25, 0, 0], [-1, 0, 0], [0, 1, 0]],
        energy_ev=-7.0,
    )
    name = f"{source}-{lock[:16]}.parquet"
    catalog = tmp / "input.json"
    atomic_json(
        catalog,
        [
            dict(
                id=source,
                credit="Original calculation",
                reader="colabfit",
                family="solids",
                origin="https://example.org",
                license="cc-by-4.0",
                version="pinned",
                role="pool",
            )
        ],
    )
    pkg.add(catalog, "provenance/catalog.json")
    path = tmp / "in.parquet"

    def add(key, split, rows, schema):
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, row_group_size=1)
        pkg.table(key, split, path, key=name)
        return digest(path)

    inv = dict(
        source=source, object=row["object"], role="pool", lock_id=lock, status="processed", frames=2
    )
    original = dict(row, forces_ev_a=[[0.25, 0.0, 0.0]] * 4) if source == "ani2x" else row
    inv["frame_sha256"] = add(
        "frames", "pool", [second, second if duplicate else original], records.SCHEMA
    )
    primary = generate(row, "force")
    if source == "ani2x":
        ref = dict(
            source_row=10,
            lock_id=lock,
            frame_row=1,
            n_atoms=4,
            reference_row=417,
            native_indices=[1, 0, 3, 2],
            different=True,
            forces_ev_a=row["forces_ev_a"],
            max_error_ev_a=0.25,
        )
        add("ani_reference", "pool", [ref], ani_reference.SCHEMA)
        params = dict(
            json.loads(primary.details),
            reference_row=417,
            reference_center=0 if swapped else 1,
            reference_doi=ani.PAPER.version,
        )
        primary = replace(
            primary, details=json.dumps(params, sort_keys=True, separators=(",", ":"))
        )
    if mislabel:
        other = next(a for a in primary.actions if a != primary.answer)
        primary = replace(primary, answer=other)
    pair = tasks.energy_prompt(row, second, np.random.default_rng(123))
    assert pair.source_rows == (10, 21)
    add("inventory", "catalog", [inv], audit.OBJECTS)
    add(
        "tasks",
        "train" if source == "ani2x" else primary.split,
        [primary.row(), pair.row()],
        tasks.SCHEMA,
    )
    if source == "ani2x":
        add("tasks_aligned", primary.split, [primary.row()], tasks.SCHEMA)
    pkg.write(
        dict(
            verified_sources=1,
            verification="fixture",
            totals=dict(verified_bytes=10, source_bytes=10),
        ),
        Path("cards/atompile.md"),
    )
    return pkg.path, primary, pair


def test_two_frames_follow_the_prompt_and_keep_credits(tmp_path):
    root, _, pair = snapshot(tmp_path)
    by_row = tmp_path / "row"
    by_id = tmp_path / "id"
    options = dict(split=pair.split, sha256=digest(root / "manifest.json"))
    result = question.export(root, by_row, row=1, **options)
    assert question.export(root, by_id, question_id=pair.id, **options) == result
    assert result["query"]["row"] == 1
    assert [item["frame_row"] for item in result["entries"]] == [1, 0]
    assert result["rows"] == result["distinct"] == 2
    assert set(json.loads((by_row / "question.json").read_bytes())) == {"id", "prompt", "actions"}
    assert json.loads((by_row / "answer.json").read_bytes())["answer"] == pair.answer
    xyz = (by_row / "frames.extxyz").read_text()
    assert xyz.index("energy=-6.0") < xyz.index("energy=-7.0")
    assert "Original calculation" in (by_row / "CREDITS.txt").read_text()
    for f, sha in result["files"].items():
        assert digest(by_id / f) == sha
    measure = runpy.run_path("scripts/check_questions.py")["measure"]
    check = measure(Snapshot(root))
    assert check["questions"] == 2 and check["splits"][pair.split]["frame_references"] == 3
    with pytest.raises(FileExistsError):
        question.export(root, by_row, row=1, **options)


def test_rejects_wrong_source_address_and_wrong_answer(tmp_path):
    for kw in ("duplicate", "mislabel"):
        folder = tmp_path / kw
        folder.mkdir()
        root, q, _ = snapshot(folder, **{kw: True})
        dest = folder / "out"
        with pytest.raises(
            ValueError, match="Missing measurement|Ambiguous measurement|Cannot reproduce"
        ):
            question.export(root, dest, row=0, split=q.split)
        assert not dest.exists()


def test_rejects_changed_snapshot_and_bad_lookups(tmp_path):
    root, q, _ = snapshot(tmp_path)
    dest = tmp_path / "out"
    for options in (
        dict(),
        dict(row=-1),
        dict(row=2),
        dict(row=1, question_id=q.id),
        dict(question_id="x"),
        dict(question_id="0" * 64),
        dict(row=0, sha256="0" * 64),
    ):
        with pytest.raises(ValueError):
            question.export(root, dest, split=q.split, **options)
    with pytest.raises(ValueError, match="outside"):
        question.export(root, root / "subdir", split=q.split, row=0)
    f = next((root / "data/frames").rglob("*.parquet"))
    f.write_bytes(f.read_bytes() + b"different")
    with pytest.raises(ValueError, match="Inconsistent table"):
        question.export(root, dest, split=q.split, row=0)
    assert not dest.exists()


def test_selects_aligned_forces_and_checks_native_index(tmp_path):
    root, q, _ = snapshot(tmp_path, "ani2x")
    dest = tmp_path / "out"
    args = cli.parser().parse_args(
        ["question", str(root), str(dest), "--split", q.split, "--id", q.id]
    )
    cli.run(args)
    summary = json.loads((dest / "selection.json").read_bytes())
    assert summary["query"]["config"] == "tasks_aligned"
    assert summary["ani_reference_rows"][0]["native_indices"] == [1, 0, 3, 2]
    assert "force_origin=ani_reference" in (dest / "frames.extxyz").read_text()
    assert pq.read_table(dest / "frames.parquet")["forces_ev_a"][0].as_py()[0] == [0.0, 0.0, 0.25]
    other = tmp_path / "mismatch"
    other.mkdir()
    root, q, _ = snapshot(other, "ani2x", swapped=True)
    with pytest.raises(ValueError, match="label source"):
        question.export(root, other / "output", row=0, split=q.split)


def test_vibration_replays_all_rotations_and_checks_labels():
    row = dict(sample(), source="pcq-pm6")
    signal = dict(
        source=row["source"],
        object=row["object"],
        source_row=row["source_row"],
        cid=187,
        state="S0",
        frequencies_cm1=[136.0, 188.0],
    )
    assert len(question.ROTATIONS) == 24
    for rotation in question.ROTATIONS:
        q = pubchemqc.flex_prompt(row, signal, question._Orientation(rotation))
        assert q and question.reproduce(q, [row], signal) == 0
    with pytest.raises(ValueError, match="molecule"):
        question.reproduce(q, [row], dict(signal, frequencies_cm1=[22.0, 118.0]))
    with pytest.raises(ValueError, match="source rows"):
        question.reproduce(q, [row], dict(signal, object="other"))
    with pytest.raises(ValueError):
        question.reproduce(replace(q, prompt=q.prompt.replace("C ", "H ", 1)), [row], signal)


def test_pcq_uses_lowdin_from_orbitals():
    row = dict(sample(), source="pcq-b3lyp")
    signal = dict(
        source=row["source"],
        object=row["object"],
        source_row=row["source_row"],
        lowdin_charges_e=[0.25, 0.5, -0.25, -0.5],
    )
    q = pubchemqc.electronic_prompt(row, signal, np.random.default_rng(54))
    assert q and question.reproduce(q, [row], signal) == 0
    with pytest.raises(ValueError):
        question.reproduce(q, [row], None)
    with pytest.raises(ValueError):
        question.reproduce(q, [row], dict(signal, lowdin_charges_e=row["charges_e"]))


def test_rebuilt_questions_must_match_even_when_archive_bytes_differ():
    replay = runpy.run_path("scripts/check_questions.py")
    part = dict(ordered_answers_sha256="e" * 64, max_angle_difference_deg=0, questions=4)
    original = dict(snapshot="0" * 64, splits=dict(train=part), sources={"crystal": {"train": 4}})

    def compare(**changes):
        rebuilt = dict(original, snapshot="1" * 64, splits=dict(train={**part, **changes}))
        replay["compare"](rebuilt, original)

    compare(max_angle_difference_deg=7.5e-7)
    with pytest.raises(ValueError, match="angle"):
        compare(max_angle_difference_deg=3e-6)
    with pytest.raises(ValueError, match="answers"):
        compare(ordered_answers_sha256="0" * 64)
    with pytest.raises(ValueError, match="coverage"):
        compare(questions=3)
