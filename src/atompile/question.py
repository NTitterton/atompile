"""Resolve a science question into measurements and replay its label offline."""

from __future__ import annotations

import itertools
import json
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import ani, ani_reference, evidence, extxyz, index, lookup, pubchemqc, records, tasks
from .fetch import atomic_json, digest
from .snapshot import Snapshot

FIELDS = {
    "frames": records.SCHEMA,
    **evidence.SIDES,
    "orbitals": pubchemqc.FIELDS,
    "ani_reference": ani_reference.SCHEMA,
}
ROTATIONS = np.stack(
    [
        rotation
        for perm in itertools.permutations(range(3))
        for signs in itertools.product((-1, 1), repeat=3)
        if np.linalg.det(rotation := np.eye(3)[list(perm)] * signs) > 0
    ]
)


@dataclass
class _Orientation:
    """Supply the displayed orientation to the original PM6 renderer."""

    axes: np.ndarray

    def permutation(self, n):
        return np.argmax(np.abs(self.axes), axis=1)

    def choice(self, options, n):
        return np.sum(self.axes, axis=0)


def _vibration(q, frame, spectrum):
    # These questions omit the original axes. A proper signed permutation
    # must reproduce all visible heavy atoms, including their H counts.
    sites = q.prompt.splitlines()[1:-2]
    xyz = np.array([[float(s) for s in line.split()[2:]] for line in sites])
    heavy = np.asarray(frame["positions_angstrom"])[np.asarray(frame["atomic_numbers"]) != 1]
    if xyz.shape != heavy.shape or not 2 <= len(heavy) <= 20:
        raise ValueError("Wrong molecule in vibration question")
    views = (heavy - heavy.mean(axis=0)) @ ROTATIONS
    for i in np.flatnonzero((abs(views - xyz) <= 0.000500001).all(axis=(1, 2))):
        if pubchemqc.flex_prompt(frame, spectrum, _Orientation(ROTATIONS[i])) == q:
            return 0.0
    raise ValueError(f"Cannot recover printed molecule and vibration band for {q.id}")


def side(q):
    if q.task == "vibration" or (q.task == "population" and q.source == "pcq-b3lyp"):
        return "orbitals"
    return evidence.SIDE.get(q.task)


def reproduce(q, frames, signal=None, refs=()):
    """Check the full rendered prompt, menu, label, split and measurement details."""
    rows = list(frames)
    if side(q) and signal is None:
        raise ValueError("Missing electronic or vibrational measurement")
    if q.source == "ani2x":
        if len(refs) != len(rows):
            raise ValueError("Missing reference forces for ANI-2x")
        if q.task == "force":
            meta = json.loads(q.details)
            if (
                meta.pop("reference_doi", None) != ani.PAPER.version
                or meta.pop("reference_row", None) != refs[0]["reference_row"]
                or meta.pop("reference_center", None) != refs[0]["native_indices"][meta["center"]]
            ):
                raise ValueError("Different ANI-2x label source")
            q = replace(
                q, details=json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False)
            )
    if side(q) == "orbitals":
        if (
            len(rows) != 1
            or len(q.source_rows) != 1
            or any(
                (row["source"], row["object"], row["source_row"])
                != (q.source, q.object, q.source_rows[0])
                for row in (signal, rows[0])
            )
        ):
            raise ValueError("Different source rows in orbital join")
        if q.task == "vibration":
            return _vibration(q, rows[0], signal)
        # PubChemQC and OMol report the two charge conventions in opposite tables.
        signal = dict(signal, mulliken_charges_e=rows[0]["charges_e"])
        rows[0] = dict(rows[0], charges_e=signal["lowdin_charges_e"])
    return evidence.reproduce(q, rows, signal)


def _pick(table, column, targets):
    """Gather only matching rows and retain their positions before filtering."""
    schema = table.schema_arrow
    wanted = pa.array(sorted(targets), type=schema.field(column).type)
    found = {}
    selected = []
    offset = 0
    for number in range(table.num_row_groups):
        keys = table.read_row_group(number, columns=[column], use_threads=False).column(0)
        indices = pc.indices_nonzero(pc.is_in(keys, value_set=wanted))
        if len(indices):
            block = table.read_row_group(number, use_threads=False).take(indices)
            for i, key in zip(indices.to_pylist(), block[column].to_pylist(), strict=True):
                if key in found:
                    raise ValueError(f"Ambiguous measurement by {column}")
                found[key] = (len(found), offset + i)
            selected.append(block)
        offset += len(keys)
    if set(found) != targets:
        raise ValueError(f"Missing measurement by {column}")
    return pa.concat_tables(selected), found


class Reader:
    """Read the inventory once. Resolve a group of questions from one source object."""

    def __init__(self, snapshot):
        self.data = snapshot
        self.tasks = "tasks_aligned" if "tasks_aligned" in snapshot.counts else "tasks"
        self.objects = {}
        for batch in snapshot.batches("inventory", "catalog", batch_size=1024):
            for entry in batch.to_pylist():
                key = (entry["source"], entry["object"])
                if key in self.objects:
                    raise ValueError("Ambiguous inventory entry")
                if (
                    entry["status"] == "processed"
                    and entry["role"] == "pool"
                    and entry["source"] not in tasks.EXCLUDE
                    and entry["frames"]
                ):
                    self.objects[key] = entry

    def _records(self, entry, kind, keys):
        path = lookup.frame_key(dict(entry, frame_row=0), "pool").replace("/frames/", f"/{kind}/")
        meta = self.data.files.get(path, {})
        if kind != "ani_reference":
            field = "frame" if kind == "frames" else "signal"
            if meta.get("sha256") != entry[field + "_sha256"]:
                raise ValueError(f"Inventory disagrees with {kind}")
        column = "system" if kind == "phonons" else "source_row"
        with lookup.read(
            self.data.root, self.data.files, path, kind, "pool", schema=FIELDS[kind]
        ) as f:
            table, positions = _pick(f, column, keys)
        return table, positions, path

    def resolve(self, questions):
        """Yield checked records in input order. Each group uses just one physical object."""
        first = questions[0]
        key = (first.source, first.object)
        if key not in self.objects or any(
            (q.source, q.object) != key or not q.source_rows for q in questions
        ):
            raise ValueError("Missing or inconsistent question source")
        obj = self.objects[key]
        targets = {n for q in questions for n in q.source_rows}
        frames, where, path = self._records(obj, "frames", targets)
        urls = [path]
        lookups = {}
        for kind in sorted({k for q in questions if (k := side(q))}):
            wanted = {q.source_rows[0] for q in questions if side(q) == kind}
            if kind == "phonons":
                wanted = set(frames["series"].take([where[v][0] for v in wanted]).to_pylist())
            table, positions, name = self._records(obj, kind, wanted)
            lookups[kind] = table, positions
            urls.append(name)
        if first.source == "ani2x":
            if self.tasks != "tasks_aligned" or "ani_reference" not in self.data.counts:
                raise ValueError("Use a snapshot with aligned ANI-2x forces and tasks")
            aligned, locations, name = self._records(obj, "ani_reference", targets)
            urls.append(name)
        for q in questions:
            rows = []
            references = []
            indices = []
            for n in q.source_rows:
                i, j = where[n]
                indices.append(j)
                batch = frames.slice(i, 1).to_batches()[0]
                if q.source == "ani2x":
                    ref = aligned.slice(locations[n][0], 1).to_pylist()[0]
                    item = dict(
                        source=q.source,
                        lock_id=obj["lock_id"],
                        source_row=n,
                        frame_row=j,
                        n_atoms=batch["n_atoms"][0].as_py(),
                    )
                    batch = lookup.replace_ani(batch, ref, item)
                    references.append(ref)
                rows.append(batch.to_pylist()[0])
            signal = None
            if kind := side(q):
                table, positions = lookups[kind]
                name = rows[0]["series"] if kind == "phonons" else q.source_rows[0]
                signal = table.slice(positions[name][0], 1).to_pylist()[0]
            delta = reproduce(q, rows, signal, references)
            yield Result(q, obj["lock_id"], urls, rows, indices, references, signal, delta)


@dataclass
class Result:
    question: tasks.Example
    lock_id: str
    tables: list[str]
    frames: list[dict]
    indices: list[int]
    references: list[dict]
    signal: dict | None
    angle_error: float


def _find(data, name, split, row, question_id):
    if (row is None) == (question_id is None):
        raise ValueError("Choose one row number or one question ID")
    if question_id is not None:
        if not isinstance(question_id, str) or not re.fullmatch("[a-f0-9]{64}", question_id):
            raise ValueError("Expected a complete lowercase question ID")
        offset = 0
        for b in data.batches(name, split, columns=["id"], batch_size=8192):
            hit = pc.indices_nonzero(pc.equal(b["id"], question_id)).to_pylist()
            if len(hit) > 1 or (hit and row is not None):
                raise ValueError("Duplicate question ID in this split")
            if hit:
                row = offset + hit[0]
            offset += len(b)
        if row is None:
            raise ValueError(f"Question absent from {name}/{split}")
    file, _, _ = next(data.shards(name, split, offset=row, take=1))
    (batch,) = data.batches(name, split, offset=row, take=1)
    if not batch.schema.equals(tasks.SCHEMA):
        raise ValueError("Unexpected science question format")
    q = tasks.Example.read(batch.to_pylist()[0])
    if q.split != split or (question_id is not None and q.id != question_id):
        raise ValueError("Wrong question or split")
    return q, row, file


def _write(folder, data, result, query, inputs):
    table = pa.Table.from_pylist(result.frames, schema=records.SCHEMA)
    pq.write_table(table, folder / "frames.parquet", compression="zstd")
    entries = []
    for frame, position in zip(result.frames, result.indices, strict=True):
        batch = pa.RecordBatch.from_pylist([frame], schema=records.SCHEMA)
        sha, locator = index.source_batch(batch, dict(frame, lock_id=result.lock_id), position)
        entry = locator.to_pylist()[0]
        if (entry["group"], entry["composition_split"]) != (result.question.group, query["split"]):
            raise ValueError("Frame has the wrong reduced composition or split")
        entries.append(dict(entry, geometry_sha256=index.hex_column(sha)[0].as_py()))
    replacements = [
        dict(
            index=i,
            doi=ani.PAPER.version,
            reference_row=r["reference_row"],
            native_indices=r["native_indices"],
            different=r["different"],
            max_error_ev_a=r["max_error_ev_a"],
        )
        for i, r in enumerate(result.references)
    ]
    q = result.question
    atomic_json(folder / "question.json", dict(id=q.id, prompt=q.prompt, actions=q.actions))
    atomic_json(
        folder / "answer.json",
        dict(
            id=q.id,
            answer=q.answer,
            task=q.task,
            details=json.loads(q.details),
            source=q.source,
            object=q.object,
            source_rows=q.source_rows,
            measurement=side(q),
            angle_replay_error_deg=result.angle_error,
        ),
    )
    output = ["frames.parquet", "question.json", "answer.json"]
    if result.signal is not None:
        key = side(q)
        file = key + ".parquet"
        pq.write_table(
            pa.Table.from_pylist([result.signal], schema=FIELDS[key]),
            folder / file,
            compression="zstd",
        )
        output.append(file)
    selection = dict(
        snapshot_sha256=data.sha256,
        query=query,
        inputs={key: data.files[key]["sha256"] for key in [*inputs, *result.tables]},
        rows=len(entries),
        distinct=len({item["geometry_sha256"] for item in entries}),
        entries=entries,
        ani_reference_rows=replacements,
        suspect_force_rows=[],
        files={name: digest(folder / name) for name in output},
    )
    extxyz.export(data.root, data.files, folder, selection)
    atomic_json(folder / "selection.json", selection)
    return selection


def export(snapshot, dest, *, split="train", row=None, question_id=None, sha256=None):
    """Verify and export one question. Coordinates follow the displayed frame order."""
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new question directory")
    data = Snapshot(snapshot, sha256=sha256)
    if dest.resolve().is_relative_to(data.root):
        raise ValueError("Keep the export outside the source snapshot")
    if split not in tasks.SPLITS:
        raise ValueError("Unknown question split")
    reader = Reader(data)
    q, row, file = _find(data, reader.tasks, split, row, question_id)
    (resolved,) = reader.resolve([q])
    keys = [file, *(k for k, _, _ in data.shards("inventory", "catalog"))]
    dest.parent.mkdir(parents=True, exist_ok=True)
    query = dict(config=reader.tasks, split=split, row=row, id=q.id)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".question-") as scratch:
        out = Path(scratch) / "verified"
        out.mkdir()
        selection = _write(out, data, resolved, query, keys)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        out.rename(dest)
    return selection
