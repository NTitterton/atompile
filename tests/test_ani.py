import io
import tarfile
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from atompile import ani
from atompile import ani_reference as ref
from atompile.fetch import atomic_json, digest, receipt_path, verify
from atompile.records import SCHEMA


def test_parse_only_author_references():
    first = "ANI-2x-wB97X-631Gd__natoms_009__ix_65305"
    second = "ANI-2x-wB97X-631Gd__natoms_009__ix_9"
    assert ani.identifiers([9, 9, 9], [["a", first], [second, first], []]) == [
        [65305],
        [9, 65305],
        [],
    ]
    with pytest.raises(ValueError):
        ani.identifiers([5], [[first]])


@pytest.mark.parametrize("bad", ["name", "double", None])
def test_tar_member_is_bound_to_one_regular_file(tmp_path, monkeypatch, bad):
    from dataclasses import asdict

    source = tmp_path / "source"
    with tarfile.open(source, "w:gz") as f:
        for _ in range(2 if bad == "double" else 1):
            m = tarfile.TarInfo("../out" if bad == "name" else ref.MEMBER)
            m.size = 3
            f.addfile(m, io.BytesIO(b"abc"))
    obj = replace(ani.OBJECT, size=source.stat().st_size, checksum="md5:" + digest(source, "md5"))
    path = obj.local(tmp_path)
    path.parent.mkdir(parents=True)
    source.rename(path)
    atomic_json(receipt_path(path), asdict(verify(obj, path)))
    monkeypatch.setattr(ani, "OBJECT", obj)
    monkeypatch.setattr(ref, "SIZE", 3)
    if bad:
        with pytest.raises(ValueError, match="archive"), ref.original(tmp_path, 0):
            pass
        assert not (tmp_path / "out").exists()
    else:
        with ref.original(tmp_path, 0) as (file, metadata):
            assert file.read_bytes() == b"abc" and metadata["sha256"] == digest(path)
        assert not file.exists()
    with pytest.raises(ValueError, match="reserve"), ref.original(tmp_path, 10**15):
        pass


def fixture():
    xyz = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1.0, 0]])
    f = np.array([[1.0, 2, 0], [-1, 0, 0], [0, -2, 0]])
    numbers = [6, 1, 1]
    row = dict(
        n_atoms=3,
        source_row=23,
        atomic_numbers=numbers,
        positions_angstrom=xyz.tolist(),
        energy_ev=-33.25,
        forces_ev_a=f[[0, 2, 1]].tolist(),
    )
    data = dict(
        species=np.array([numbers]),
        coordinates=xyz[[0, 2, 1]][None, :, :],
        forces=f[[0, 2, 1]][None, :, :] / ref.HARTREE_EV,
        energies=np.array([-33.25 / ref.HARTREE_EV]),
    )
    frame = pa.RecordBatch.from_pylist([row], schema=SCHEMA)
    targets = pa.RecordBatch.from_pydict(
        {"source_row": frame["source_row"], "n_atoms": frame["n_atoms"], "original": [[0]]}
    )
    return frame, targets, data, f


def test_recover_vectors_by_coordinate_only_then_measure_order_difference():
    frame, targets, data, f = fixture()
    b = ref.transform(frame, "a", 5, targets, {3: data})
    row = b.to_pylist()[0]
    assert row["source_row"] == 23 and row["frame_row"] == 5
    assert row["different"] and row["raw_large_residual"] and not row["reference_large_residual"]
    assert row["native_indices"] == [0, 2, 1] and row["reference_torque_ev"] == 0
    assert row["forces_ev_a"] == f.tolist() and row["changed_direction"] == 2
    assert ref.summarize(pa.Table.from_batches([b]))["flagged_and_different"] == 1
    data["forces"][:] = 0
    second = ref.transform(frame, "a", 5, targets, {3: data})
    assert second["native_indices"].equals(b["native_indices"])
    assert second["forces_ev_a"][0].as_py() == np.zeros((3, 3)).tolist()


def test_never_guess_when_sites_overlap_or_reference_row_is_wrong():
    frame, targets, data, _ = fixture()
    for k in ("species", "coordinates", "energies"):
        wrong = {**data, k: data[k] + 1}
        with pytest.raises(ValueError):
            ref.transform(frame, "a", 5, targets, {3: wrong})
    z = np.array([[1, 1]])
    xyz = np.zeros((1, 2, 3))
    with pytest.raises(ValueError, match="unique"):
        ref.order(z, xyz, z, xyz)
    with pytest.raises(ValueError, match="unique"):
        ref.order(z, xyz, z, xyz + 0.0001)
    with pytest.raises(ValueError, match="locator"):
        ref.transform(frame, "a", 5, targets.set_column(0, "source_row", pa.array([21])), {3: data})


def test_extract_keeps_unmodified_atoms_and_maximum_in_sync(tmp_path):
    import pyarrow.parquet as pq

    from atompile import lookup

    frame, targets, data, f = fixture()
    matched = ref.transform(frame, "b" * 64, 0, targets, {3: data})
    entry = dict(source="ani2x", lock_id="b" * 64, source_row=23, n_atoms=3, frame_row=0)
    path = "data/ani_reference/pool/ani2x-" + "b" * 16 + ".parquet"
    dest = tmp_path / path
    dest.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_batches([matched]), dest)
    files = {
        path: dict(
            config=ref.CONFIG, split="pool", bytes=dest.stat().st_size, sha256=digest(dest), rows=1
        )
    }
    provenance = []
    result = list(lookup.with_reference(tmp_path, files, "pool", [entry], [frame], provenance))
    assert len(result) == 1 and result[0].schema.equals(SCHEMA)
    row = result[0].to_pylist()[0]
    assert row["forces_ev_a"] == f.tolist()
    assert row["max_force_ev_a"] == pytest.approx(np.sqrt(5))
    assert row["positions_angstrom"] == frame["positions_angstrom"][0].as_py()
    assert provenance[0]["index"] == 0 and provenance[0]["native_indices"] == [0, 2, 1]
    with pytest.raises(ValueError, match="locator"):
        lookup.replace_ani(frame, matched.to_pylist()[0], dict(entry, source_row=0))
    with pytest.raises(ValueError, match="Invalid original"):
        lookup.replace_ani(frame, dict(matched.to_pylist()[0], forces_ev_a=[[0, 0, 0]]), entry)
    dest.write_text("corrupt")
    with pytest.raises(ValueError, match="Inconsistent"):
        list(lookup.with_reference(tmp_path, files, "pool", [entry], [frame], []))


def test_reference_labels_keep_the_same_prompt_and_expose_ineligible_targets():
    from atompile import ani_labels, tasks

    frame, targets, data, _ = fixture()
    raw = frame.to_pylist()[0]
    raw.update(source="ani2x", object="sample", method="sample")
    item = ref.transform(frame, "a", 0, targets, {3: data}).to_pylist()[0]
    question = tasks.site_prompt(raw, np.random.default_rng(0), "force")
    assert question is not None
    change = ani_labels.comparison("tasks", question, raw, item)
    assert change["different_vector"] and change["different_answer"] and change["eligible"]
    assert change["reference_answer"] != change["stored_answer"] and change["id"] == question.id
    item["forces_ev_a"][change["center"]] = [1.0, 1.0, 0.0]
    review = ani_labels.comparison("tasks", question, raw, item)
    assert not review["eligible"] and review["reference_answer"] is None
    stats = ani_labels.summarize([change, review])["tasks"]
    assert stats == dict(
        total=2, eligible=1, ambiguous_or_outside_limits=1, different_vector=2, different_answer=1
    )
    with pytest.raises(ValueError, match="Wrong force record"):
        ani_labels.comparison("tasks", question, raw, dict(item, source_row=42))


def test_scoring_keeps_the_predictions_and_replaces_only_confirmed_sites():
    import runpy
    from pathlib import Path

    sensitive = runpy.run_path(str(Path("scripts/force_sensitivity.py")))["sensitive"]
    raw = [
        dict(task="force", id=str(i), answer="A", moves=[g])
        for i, g in enumerate(["A", "A", "B", "B"])
    ]
    labels = {
        "0": dict(stored_answer="A", reference_answer="B", eligible=True),
        "1": dict(stored_answer="A", reference_answer=None, eligible=False),
    }
    summary = dict(
        tasks=dict(
            force=dict(accuracy=0.5, count=4), shell=dict(accuracy=1), gear=dict(accuracy=0)
        ),
        score=0.35,
        components=dict(science=0.75, gear=0.25),
    )
    cfg = dict(science=0.2, gear=0.8)
    result = sensitive(raw, labels, summary, cfg)
    assert result["as_scored"]["accuracy"] == 0.5
    assert result["eligible_original"]["rows"] == 3
    assert result["omit_ani2x"]["rows"] == 2
    assert result["eligible_original"]["composite"] == pytest.approx(0.30)
    with pytest.raises(ValueError, match="Mismatch"):
        sensitive(raw, labels, dict(summary, score=0.25), cfg)


def test_default_questions_use_the_reference_and_keep_frozen_rows():
    import json

    from atompile import aligned, ani_labels, tasks

    frame, targets, data, _ = fixture()
    raw = dict(frame.to_pylist()[0], source="ani2x", object="sample", method="sample")
    refrow = ref.transform(frame, "a", 0, targets, {3: data}).to_pylist()[0]
    question = tasks.site_prompt(raw, np.random.default_rng(0), "force")
    label = ani_labels.comparison("tasks", question, raw, refrow)
    other = replace(question, source="untouched", prompt="another example")
    raw_rows = pa.Table.from_pylist([other.row(), question.row()], schema=tasks.SCHEMA)
    labels = {question.id: label}
    got = aligned.relabel(raw_rows, labels)
    assert not labels and got.schema.equals(tasks.SCHEMA)
    first, changed = map(tasks.Example.read, got.to_pylist())
    assert first == other
    assert (
        changed.id == question.id and changed.answer == label["reference_answer"] != question.answer
    )
    details = json.loads(changed.details)
    assert details["reference_doi"] == ani.PAPER.version
    assert details["target_force_ev_a"] == label["reference_target_ev_a"]
    assert tasks.Example.read(raw_rows.to_pylist()[1]) == question
    with pytest.raises(ValueError, match="Unmatched"):
        aligned.relabel(raw_rows, labels)
    with pytest.raises(ValueError, match="signed axis"):
        aligned.patch(question, dict(label, reference_answer=question.answer))
    with pytest.raises(ValueError, match="different question"):
        aligned.patch(question, dict(label, center=45))
    refrow["forces_ev_a"][label["center"]] = [0.0, 0.0, 0.0]
    excluded = ani_labels.comparison("tasks", question, raw, refrow)
    assert (
        aligned.relabel(raw_rows, {question.id: excluded}).to_pylist()
        == raw_rows.slice(0, 1).to_pylist()
    )


def test_independent_force_order_audit_requires_a_bijection():
    import runpy

    classify = runpy.run_path("scripts/ani_order.py")["classify"]
    z = np.array([1, 1, 1, 6])
    f = np.arange(12).reshape(4, 3)
    order = np.array([2, 0, 1, 3])
    r = classify(z, f, f[order], order)
    assert r["requires_permutation"] and r["native_sequence"] and r["moved"] == 3
    assert r["native_max_ev_a"] == 0 and not r["native_cross_species"]
    assert not classify(z, f, f[order] + 0.002, order)["native_sequence"]
    with pytest.raises(ValueError, match="permutation"):
        classify(z, f, f[order], [0, 1, 0, 2])
