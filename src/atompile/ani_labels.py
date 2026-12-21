"""Evaluate the original ANI reference at fixed, previously asked force sites."""

from __future__ import annotations

import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import ani_reference, evidence, records, tasks
from .fetch import atomic_json, digest

NAME = "ani_force_labels"
SCHEMA = pa.schema(
    {
        "collection": pa.string(),
        "split": pa.string(),
        "id": pa.string(),
        "lock_id": pa.string(),
        "source_row": pa.int64(),
        "frame_row": pa.int64(),
        "reference_row": pa.int64(),
        "center": pa.int32(),
        "native_center": pa.int32(),
        "stored_target_ev_a": pa.list_(pa.float64(), 3),
        "reference_target_ev_a": pa.list_(pa.float64(), 3),
        "stored_answer": pa.string(),
        "reference_answer": pa.string(),
        "eligible": pa.bool_(),
        "different_vector": pa.bool_(),
        "different_answer": pa.bool_(),
    },
    metadata={b"atompile": b"ani-force-labels-v1"},
)


def comparison(name, ex, frame, ref):
    if (
        ex.source != "ani2x"
        or ex.task != "force"
        or ex.source_rows != (ref["source_row"],)
        or frame["source_row"] != ref["source_row"]
        or len(frame["atomic_numbers"]) != ref["n_atoms"]
    ):
        raise ValueError("Wrong force record")
    evidence.reproduce(ex, [frame], None)
    args = json.loads(ex.details)
    center = args["center"]
    original = np.asarray(args["target_force_ev_a"])
    f = np.asarray(ref["forces_ev_a"][center]) @ np.asarray(args["basis"])
    ranks = np.sort(abs(f))
    if f.shape != (3,) or not np.isfinite(f).all():
        raise ValueError("Invalid reference force")
    eligible = bool(0.05 < np.linalg.norm(f) < 30 and ranks[1] <= 0.93 * ranks[2])
    answer = None
    if eligible:
        axis = int(abs(f).argmax())
        answer = ex.actions[2 * axis + int(f[axis] < 0)]
        detail = json.dumps(
            dict(args, target_force_ev_a=f.tolist()),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        corrected = replace(ex, answer=answer, details=detail)
        evidence.reproduce(corrected, [dict(frame, forces_ev_a=ref["forces_ev_a"])], None)
    return dict(
        collection=name,
        split=ex.split,
        id=ex.id,
        lock_id=ref["lock_id"],
        source_row=ref["source_row"],
        frame_row=ref["frame_row"],
        reference_row=ref["reference_row"],
        center=center,
        native_center=ref["native_indices"][center],
        stored_target_ev_a=original.tolist(),
        reference_target_ev_a=f.tolist(),
        stored_answer=ex.answer,
        reference_answer=answer,
        eligible=eligible,
        different_vector=bool(np.linalg.norm(original - f) > ani_reference.MAX_FORCE_DIFFERENCE),
        different_answer=answer != ex.answer if eligible else None,
    )


def collect(folder, report, frozen, splits):
    candidates = defaultdict(list)
    used = {}
    for part, entry in sorted(json.loads(report.read_bytes())["files"].items()):
        s, filename = Path(part).parts
        if s not in splits:
            continue
        path = folder / s / filename
        table = pq.ParquetFile(path)
        if (
            digest(path) != entry["sha256"]
            or not table.schema_arrow.equals(tasks.SCHEMA)
            or table.metadata.num_rows != entry["rows"]
        ):
            raise ValueError("Wrong curriculum contents")
        for b in table.iter_batches(8192, use_threads=False):
            keep = pc.and_(pc.equal(b["source"], "ani2x"), pc.equal(b["task"], "force"))
            for raw in b.filter(keep).to_pylist():
                item = tasks.Example.read(raw)
                if item.split != s:
                    raise ValueError("Wrong question partition")
                candidates[item.object].append(("tasks", item))
        used["tasks/" + part] = entry["sha256"]
    groups, proofs = evidence.inputs(frozen, splits, selection=["ani2x"])
    for jobs in groups.values():
        for _, stage, _, ex in jobs:
            if ex.task == "force":
                candidates[ex.object].append((stage + "_science", ex))
    return candidates, {**used, **proofs}


def summarize(rows):
    stats = defaultdict(Counter)
    for r in rows:
        info = stats[r["collection"]]
        info["total"] += 1
        info["different_vector"] += r["different_vector"]
        info["eligible"] += r["eligible"]
        info["ambiguous_or_outside_limits"] += not r["eligible"]
        info["different_answer"] += bool(r["different_answer"])
    return {k: dict(v) for k, v in sorted(stats.items())}


def build(root, reference, report, frozen, dest, *, dev=False):
    if dest.exists():
        raise FileExistsError(dest)
    splits = tasks.SPLITS[:-1] if dev else tasks.SPLITS
    wanted, proofs = collect(root / "tasks", report, frozen, splits)
    original = reference / "manifest.json"
    source = json.loads(original.read_bytes())
    ani_reference.validate(source, root / "quality" / "manifest.json")
    meta = dict(
        version="ani-force-labels-v1",
        original=digest(original),
        curriculum=digest(report),
        evidence=digest(Path(evidence.__file__)),
        tasks=digest(Path(tasks.__file__)),
        procedure=digest(Path(__file__)),
        inputs=proofs,
        files={},
        counts={},
    )
    by_name = {v["object"]: (name, v) for name, v in source["files"].items()}
    output = defaultdict(list)
    seen = set()
    for j, (key, jobs) in enumerate(sorted(wanted.items()), 1):
        file, info = by_name[key]
        parent = root / "frames" / "ani2x" / file
        if digest(parent) != info["frame_sha256"] or digest(reference / file) != info["sha256"]:
            raise ValueError("Reference data changed")
        ids = {ex.source_rows[0] for _, ex in jobs}
        raw = evidence.fetch_rows(parent, records.SCHEMA, "source_row", ids)
        targets = evidence.fetch_rows(reference / file, ani_reference.SCHEMA, "source_row", ids)
        for collection, ex in jobs:
            n = ex.source_rows[0]
            if (collection, ex.id) in seen or targets[n]["lock_id"] != info["lock_id"]:
                raise ValueError("Duplicated question or different original ANI source")
            seen.add((collection, ex.id))
            output[ex.split].append(comparison(collection, ex, raw[n], targets[n]))
        if j % 25 == 0:
            print("Objects", j, "examples", len(seen), flush=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        result = Path(tmp) / "labels"
        result.mkdir()
        for s in splits:
            rows = sorted(output[s], key=lambda r: (r["collection"], r["id"]))
            if not rows:
                raise ValueError("No ANI force questions in split")
            file = result / (s + ".parquet")
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), file, compression="zstd")
            meta["files"][s] = dict(rows=len(rows), sha256=digest(file))
            meta["counts"][s] = summarize(rows)
        atomic_json(result / "manifest.json", meta)
        result.rename(dest)
    return meta


def add_release(package, folder, reference):
    path = folder / "manifest.json"
    data = json.loads(path.read_bytes())
    if (
        data["original"] != digest(reference / "manifest.json")
        or data["curriculum"] != package.files["provenance/tasks.json"]["sha256"]
        or data["procedure"] != digest(Path(__file__))
        or data["evidence"] != digest(Path(evidence.__file__))
        or data["tasks"] != digest(Path(tasks.__file__))
        or set(data["files"]) != set(tasks.SPLITS)
        or any(
            package.files["data/" + file]["sha256"] != proof
            for file, proof in data["inputs"].items()
        )
    ):
        raise ValueError("Mismatched ANI task and reference inputs")
    for split, meta in data["files"].items():
        src = folder / (split + ".parquet")
        table = pq.ParquetFile(src)
        if (
            not table.schema_arrow.equals(SCHEMA)
            or summarize(table.read().to_pylist()) != data["counts"][split]
        ):
            raise ValueError("Changes in ANI label counts")
        package.table(NAME, split, src, rows=meta["rows"], sha256=meta["sha256"])
    package.add(path, "provenance/ani_force_labels.json")
