"""Restore placement games from Machines v1, without a CAD cache, Torch or a native build."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from atompile.atlas import referenced
from atompile.snapshot import Snapshot
from nanollm.posttrain.moving_arena import GEAR_ACTIONS, MovingBrief

from . import kinetic as k
from . import turn_arrays as ta

MACHINES = "d830a58c9809a4da57c4e49cc23cf3e899a9e8b57647a546e5fb2f0b96b5d737"
# SHA-256 of the arrays, in the original row order. See reports/full-short.json.
PINS = {
    "train": (
        "6a9c299d68a39277c87805af71960a797bfd9236784db8d4be35e24e06a0e23f",
        "33780a2c446e83a30e29c83c827174be647ad72c8707cd34951acc139ec2115e",
    ),
    "play": (
        "0532cf981e3c4956a6e84feab49630822239d1667b869cf4947c36991e96829c",
        "364841cee0fbe0939e01a39a872c86daa43ccd68c2ee22efafa4022f18879595",
    ),
}


def motion(source, mesh):
    """Read just the referenced cells for fitting. Preserve the physical lookup order."""
    if source.sha256 != MACHINES or k.split_for(mesh) != "train":
        raise ValueError("Expected a Machines v1 training pair")
    index_cols = ("clock", "span_id", "axial_id", "load_pn_nm", "pitch_ps", "status", "steps")
    columns = ["mesh", *index_cols, *k.METRICS]
    paths = [
        referenced(source.root, source.files, f"data/gear_moving/train/{mesh}-k{i}.parquet")
        for i in k.CLOCKS
    ]
    data = pq.read_table(paths, columns=columns, use_threads=False)
    v = {key: data[key].to_numpy() for key in columns}
    index = (
        k.axis(v["clock"], k.CLOCKS),
        v["span_id"],
        v["axial_id"],
        k.axis(v["load_pn_nm"], k.LOADS),
        k.axis(v["pitch_ps"], k.SPEEDS),
    )
    ids = np.ravel_multi_index(index, k.SHAPE)
    order = ids.argsort()
    if not (v["mesh"] == mesh).all() or not np.array_equal(ids[order], np.arange(np.prod(k.SHAPE))):
        raise ValueError("Missing or repeated motion cells")
    v["state"] = k.axis(v["status"], k.STATES)
    v["completion"] = v["steps"] / np.rint(k.PITCHES * v["pitch_ps"] / k.DT)
    return k.Motions(
        mesh,
        {name: v[name][order].reshape(k.SHAPE) for name in (*k.METRICS, "state", "completion")},
    )


def feedback(source, role, rows):
    """Match the two complete reward arrays before training or serving any episode."""
    if role not in PINS or source.sha256 != MACHINES or tuple(GEAR_ACTIONS) != ta.CODES:
        raise ValueError("Expected train or play from the original Machines release")
    if len(rows) != ta.SIZES[role]:
        raise ValueError("Incomplete selection of fitting questions")
    briefs = [MovingBrief(**json.loads(r["details"])) for r in rows]
    obs = {name: motion(source, name) for name in sorted({b.mesh for b in briefs})}
    d = np.empty((len(rows), ta.N, 36), np.float64)
    ok = np.empty(d.shape, np.bool_)
    for i, b in enumerate(briefs):
        trials = b.outcomes(obs[b.mesh])
        _, valid, _ = k.assess(trials, b.support, b.goal)
        ok[i] = valid
        d[i] = np.where(valid, trials["delivery_fraction"], 0.0)
    if (ta.array_key(d), ta.array_key(ok)) != PINS[role]:
        raise ValueError("The short trials differ from the verified arrays")
    return d, ok


def game(folder: Path, *, role="play"):
    """Rebuild the two-pitch game on either of the two fitting roles, with no test reads."""
    if role not in PINS:
        raise ValueError("Use a fitting role for learning")
    source = Snapshot(folder, sha256=MACHINES)
    path = referenced(source.root, source.files, f"data/design/{role}/drive.parquet")
    with pq.ParquetFile(path) as file:
        rows = file.read(columns=["id", "prompt", "details"], use_threads=False).to_pylist()
    d, ok = feedback(source, role, rows)
    questions = tuple(
        dict(id=r["id"], mesh=json.loads(r["details"])["mesh"], prompt=r["prompt"], cohort=role)
        for r in rows
    )
    return ta.Game(questions, d, ok)
