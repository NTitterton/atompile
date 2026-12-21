"""Pair an answer with its actual geometry and the three independently saved predictions."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import evidence, records
from .fetch import digest

SITE_TASKS = ("species", "force", "angle", "shell")
POLICIES = ("pretrained", "supervised", "self_play")
NAMES = dict(
    species="Missing atom",
    force="Force",
    angle="Angle",
    shell="Neighbors",
    density="Density",
    population="Charge",
    energy="Energy",
    phonon="Phonons",
)


def coordinates(frame, indices=None, positions=None):
    if positions is None:
        positions = frame["positions_angstrom"]
    if indices is None:
        indices = range(frame["n_atoms"])
    return [
        [i, records.SYMBOLS[frame["atomic_numbers"][i]], *(round(float(v), 6) for v in xyz)]
        for i, xyz in zip(indices, positions, strict=True)
    ]


def item(row):
    evidence.check_row(row)
    task = row["task"]
    frames = row["frames"]
    first = frames[0]
    lines = row["prompt"].splitlines()
    options = lines[-2].split("  ")
    if task not in NAMES or [opt.split(" ", 1)[0] for opt in options] != row["actions"]:
        raise ValueError("Unexpected science option")
    details = json.loads(row["details"])
    data = dict(
        id=row["id"],
        task=task,
        source=row["source"],
        method=first["method"],
        object=row["object"],
        rows=row["source_rows"],
        prompt=row["prompt"],
        answer=row["answer"],
        options=[opt.split(" ", 1)[1] for opt in options],
        signals=details,
    )
    if task in SITE_TASKS:
        xyz, radius, _ = evidence.match_sites(first, details, lines[2:-2], task == "species")
        sites = [details["center"], *details["neighbor_indices"]]
        data["atoms"] = [coordinates(first, sites, np.vstack([np.zeros(3), xyz]))]
        data["radii"] = np.round(radius, 6).tolist()
        if task == "shell":
            limit = float(re.search(r"within ([0-9.]+) Å", lines[0])[1])
            data["cutoff"] = limit
            if int((radius <= limit).sum()) != details["within"]:
                raise ValueError("Neighborhood count drifted")
    else:
        data["atoms"] = [coordinates(frame) for frame in frames]
        data["cells"] = [
            np.asarray(frame["cell_angstrom"]).round(6).tolist() if any(frame["pbc"]) else None
            for frame in frames
        ]
        if task == "density":
            signal = row["density"]
            lengths = [
                signal["distances_angstrom"][signal["pairs"].index(p)] for p in details["pairs"]
            ]
            positions = np.array(first["positions_angstrom"])
            direct = [np.linalg.norm(positions[i] - positions[j]) for i, j in details["pairs"]]
            if not np.allclose(lengths, direct, rtol=2e-5, atol=2e-5):
                raise ValueError("Midpoint is not on this displayed pair")
    return data


def read(path):
    return json.loads(path.read_bytes())


def policies(folder):
    summary = read(folder / "result.json")
    selection = summary["selection"]
    if selection["recommended"] not in POLICIES[1:]:
        raise ValueError("Missing checkpoint decision")
    results = {}
    for label in POLICIES:
        path = folder / (label + ".json")
        if digest(path) != summary["results"][label]["predictions_sha256"]:
            raise ValueError("Prediction file differs from the locked test report")
        rows = read(path)
        relevant = [r for r in rows if r["task"] in NAMES]
        found = {r["id"]: r for r in relevant}
        if len(rows) != summary["count"] or len(relevant) != len(found):
            raise ValueError("Repeated science result or missing predictions")
        results[label] = found
    return results, summary


def join(sample, prediction):
    if any(prediction[k] != sample[k] for k in ("id", "answer", "task")):
        raise ValueError("Incorrectly matched prompt and outcome")
    options = sample["options"]
    move = prediction["moves"][0]
    p = prediction["probabilities"][0]
    mass = prediction["legal_mass"]
    if (
        move not in "ABCDEF"[: len(options)]
        or len(move) != 1
        or not (0 <= mass <= 1 and 0 <= p <= 1)
    ):
        raise ValueError("Invalid predicted action or probability")
    return [move, round(p, 6), round(mass, 9)]


def make(folder, test=None):
    """Use validation only for preview. The test build includes every held-out science prompt."""
    split = "validation" if test is None else "test"
    meta = read(folder / "manifest.json")
    path = folder / (split + ".parquet")
    if digest(path) != meta["files"][split]["sha256"]:
        raise ValueError("Changed atomistic evidence")
    models, summary = policies(test) if test else ({}, {})
    table = pq.ParquetFile(path)
    if not table.schema_arrow.equals(evidence.SCHEMA):
        raise ValueError("Wrong evidence schema")
    items = []
    for batch in table.iter_batches(batch_size=128):
        for row in batch.to_pylist():
            if row["split"] != split:
                raise ValueError("Wrong split")
            data = item(row)
            data["predictions"] = [join(data, m[data["id"]]) for m in models.values()]
            items.append(data)
    ids = {r["id"] for r in items}
    counts = Counter(r["task"] for r in items)
    if (
        len(ids) != len(items)
        or any(m.keys() != ids for m in models.values())
        or set(counts) != set(NAMES)
    ):
        raise ValueError("Incomplete comparison")
    items.sort(key=lambda row: (list(NAMES).index(row["task"]), row["id"]))
    payload = dict(
        split=split,
        names=NAMES,
        items=items,
        input_sha256=digest(path),
        policies=list(models),
        sources=len({r["source"] for r in items}),
    )
    if test:
        for i, label in enumerate(POLICIES):
            correct = Counter(r["task"] for r in items if r["answer"] == r["predictions"][i][0])
            score = np.mean([correct[k] / n for k, n in counts.items()])
            expected = summary["results"][label]["components"]["science"]
            if abs(score - expected) > 1e-7:
                raise ValueError("Different mean per-task science score")
        choice = summary["selection"]
        payload.update(
            model=summary["model"],
            recommended=choice["recommended"],
            epochs={k: v["epoch"] for k, v in choice["alternatives"].items()},
            report_sha256=digest(test / "result.json"),
        )
    return payload


def reference_force(sample, label, ref):
    """Reproject the author's force into the original prompt basis without changing the input."""
    signals = sample["signals"]
    idx = signals["center"]
    axes = np.asarray(signals["basis"])
    sites = ref["native_indices"]
    f = np.asarray(ref["forces_ev_a"])
    if (
        sample["source"] != "ani2x"
        or sample["task"] != "force"
        or sample["id"] != label["id"]
        or sample["answer"] != label["stored_answer"]
        or sample["rows"] != [label["source_row"]]
        or label["center"] != idx
        or any(ref[k] != label[k] for k in ("lock_id", "source_row", "frame_row", "reference_row"))
        or sorted(sites) != list(range(ref["n_atoms"]))
        or not 0 <= idx < ref["n_atoms"]
        or label["native_center"] != sites[idx]
        or signals["target_force_ev_a"] != label["stored_target_ev_a"]
        or axes.shape != (3, 3)
        or not np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1e-12)
        or f.shape != (ref["n_atoms"], 3)
        or not np.isfinite(f).all()
        or sample["options"] != ["+x", "-x", "+y", "-y", "+z", "-z"]
        or not label["eligible"]
    ):
        raise ValueError("Unmatched force example or site index")
    v = f[idx] @ axes
    axis = int(abs(v).argmax())
    answer = "ABCDEF"[2 * axis + int(v[axis] < 0)]
    if (
        not 0.05 < np.linalg.norm(v) < 30
        or np.partition(abs(v), 1)[1] > 0.93 * abs(v[axis])
        or not np.allclose(v, label["reference_target_ev_a"], rtol=0, atol=1e-10)
        or label["reference_answer"] != answer
        or label["different_answer"] != (answer != sample["answer"])
    ):
        raise ValueError("Reference force or choice differs")
    original = dict(
        answer=sample["answer"],
        force=signals["target_force_ev_a"],
        native_center=sites[idx],
        reference_row=ref["reference_row"],
        different=label["different_answer"],
    )
    return dict(
        sample,
        answer=answer,
        signals=dict(signals, target_force_ev_a=v.tolist()),
        original=original,
    )


def align(payload, data):
    """Correct labels after matching predictions to the historical questions."""
    from . import exam

    split = payload["split"]
    names = (
        {"continuation_science"} if split == "test" else {"trial_science", "continuation_science"}
    )
    labels = {}
    for r in exam._rows(data, "ani_force_labels", split):
        if r["collection"] in names:
            if r["id"] in labels:
                raise ValueError("Duplicate ANI label")
            labels[r["id"]] = r
    # The reference row is in the original archive. The frame row indexes this local shard.
    lookups = {}
    for r in labels.values():
        path = f"data/ani_reference/pool/ani2x-{r['lock_id'][:16]}.parquet"
        lookups.setdefault(path, set()).add(r["frame_row"])
    refs = {}
    for path, needed in lookups.items():
        with data._open(path) as reader:
            table = reader.read(use_threads=False)
            for r in table.take(sorted(needed)).to_pylist():
                refs[r["lock_id"], r["frame_row"]] = r
    aligned = []
    for row in payload["items"]:
        label = labels.pop(row["id"], None)
        if (row["task"] == "force" and row["source"] == "ani2x") != (label is not None):
            raise ValueError("Missing or unexpected ANI force annotation")
        if label:
            row = reference_force(row, label, refs[label["lock_id"], label["frame_row"]])
        aligned.append(row)
    if labels:
        raise ValueError("Unused force annotations")
    keys = {key["id"]: key for _, key in exam._labels(data, split)}
    if any(keys[r["id"]]["answer"] != r["answer"] for r in aligned) or len(keys) != len(aligned):
        raise ValueError("Answers differ from aligned science exam")
    return dict(
        payload,
        items=aligned,
        reference=data.sha256,
        aligned=sum("original" in r for r in aligned),
        corrected=sum(r.get("original", {}).get("different", False) for r in aligned),
    )


def build(folder, test, target, *, snapshot=None):
    payload = make(folder, test)
    if snapshot is not None:
        if (
            digest(folder / "manifest.json")
            != snapshot.files["provenance/science-evidence.json"]["sha256"]
        ):
            raise ValueError("Evidence manifest is not the one used in this snapshot")
        payload = align(payload, snapshot)
    template = Path(__file__).with_name("bench.html").read_text()
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if template.count("%%SCIENCE%%") != 1:
        raise ValueError("Malformed science template")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template.replace("%%SCIENCE%%", text.replace("<", "\\u003c")))
    return len(payload["items"])
