"""An immediately trainable question view using the original ANI-2x release at fixed sites."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import ani, ani_labels, tasks
from .fetch import atomic_json, digest

NAME = "tasks_aligned"


def patch(example, label):
    """Verify the old and new directions in the actual question axes before relabeling."""
    info = json.loads(example.details)
    if (
        example.task != "force"
        or example.source != "ani2x"
        or example.id != label["id"]
        or example.split != label["split"]
        or label["collection"] != "tasks"
        or example.source_rows != (label["source_row"],)
        or info["center"] != label["center"]
        or info["target_force_ev_a"] != label["stored_target_ev_a"]
        or example.answer != label["stored_answer"]
        or len(example.actions) != 6
    ):
        raise ValueError("Force audit points to a different question")
    f = np.array(label["reference_target_ev_a"], dtype=float)
    if f.shape != (3,) or not np.isfinite(f).all():
        raise ValueError("Invalid author force vector")
    a = int(abs(f).argmax())
    ranks = np.sort(abs(f))
    eligible = 0.05 < np.linalg.norm(f) < 30 and ranks[1] <= 0.93 * ranks[2]
    answer = example.actions[2 * a + int(f[a] < 0)] if eligible else None
    if label["eligible"] != eligible or answer != label["reference_answer"]:
        raise ValueError("Mismatched eligibility or signed axis")
    if not eligible:
        return None
    info.update(
        target_force_ev_a=f.tolist(),
        reference_doi=ani.PAPER.version,
        reference_row=label["reference_row"],
        reference_center=label["native_center"],
    )
    return answer, json.dumps(info, allow_nan=False, sort_keys=True, separators=(",", ":"))


def relabel(table, labels):
    """Consume a map of checks exactly once. All other prompts and labels pass through."""
    if not table.schema.equals(tasks.SCHEMA):
        raise ValueError("Wrong question schema")
    ids = pc.indices_nonzero(
        pc.and_(pc.equal(table["source"], "ani2x"), pc.equal(table["task"], "force"))
    )
    if not len(ids):
        return table
    keep = np.ones(len(table), dtype=bool)
    answers = table["answer"].to_pylist()
    details = table["details"].to_pylist()
    for i, row in zip(ids.to_pylist(), table.take(ids).to_pylist(), strict=True):
        ex = tasks.Example.read(row)
        if ex.id not in labels:
            raise ValueError("Unmatched or repeated ANI-2x question")
        update = patch(ex, labels.pop(ex.id))
        if update is None:
            keep[i] = False
        else:
            answers[i], details[i] = update
    for key, column in [("details", details), ("answer", answers)]:
        pos = table.schema.get_field_index(key)
        table = table.set_column(pos, table.schema.field(pos), pa.array(column, type=pa.string()))
    return table.filter(keep)


def add_release(pkg, folder, splits=tasks.SPLITS):
    """Build from the exact files being published. Keep raw tasks for replay only."""
    report = dict(
        version="tasks-aligned-v1",
        procedure=digest(Path(__file__)),
        curriculum=pkg.files["provenance/tasks.json"]["sha256"],
        corrections=pkg.files["provenance/ani_force_labels.json"]["sha256"],
        doi=ani.PAPER.version,
        counts={},
    )
    audit = json.loads((folder / "manifest.json").read_bytes())
    if (
        digest(folder / "manifest.json") != report["corrections"]
        or report["curriculum"] != audit["curriculum"]
    ):
        raise ValueError("Different corrections or curriculum")
    with tempfile.TemporaryDirectory(dir=pkg.path) as scratch:
        for split in splits:
            proof = folder / (split + ".parquet")
            if digest(proof) != audit["files"][split]["sha256"]:
                raise ValueError("Mismatched force checks")
            table = pq.ParquetFile(proof).read(use_threads=False)
            if not table.schema.equals(ani_labels.SCHEMA):
                raise ValueError("Wrong label schema")
            labels = {
                r["id"]: r for r in table.filter(pc.equal(table["collection"], "tasks")).to_pylist()
            }
            counts = audit["counts"][split]["tasks"]
            if len(labels) != counts["total"]:
                raise ValueError("Missing or duplicate force questions")
            n = 0
            for key in pkg.configs["tasks"][split]:
                src = pkg.path / key
                if digest(src) != pkg.files[key]["sha256"]:
                    raise ValueError("Changed question shard")
                raw = pq.ParquetFile(src).read(use_threads=False)
                revised = relabel(raw, labels)
                if not len(revised):
                    continue
                if revised is raw:
                    pkg.table(NAME, split, src)
                else:
                    path = Path(scratch) / Path(key).name
                    pq.write_table(revised, path, compression="zstd")
                    pkg.table(NAME, split, path)
                    path.unlink()
                n += len(revised)
            original = pkg.totals["tasks"][split]
            if labels or not n or n != original - counts["ambiguous_or_outside_limits"]:
                raise ValueError("Unconsumed corrections or unexpected label count")
            report["counts"][split] = dict(
                original=original,
                retained=n,
                corrected_targets=counts["eligible"],
                changed_answers=counts["different_answer"],
                excluded=original - n,
            )
        path = Path(scratch) / "tasks_aligned.json"
        atomic_json(path, report)
        pkg.add(path, "provenance/tasks_aligned.json")
    return report
