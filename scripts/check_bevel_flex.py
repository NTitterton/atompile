"""Recreate the matched contact study from a portable static force dataset."""

import argparse
import math
from pathlib import Path

import bevel_flex_package as package
import bevel_relax as study
import numpy as np
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.snapshot import Snapshot
from nanollm.bevel import relaxed


def close(a, b):
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(close(v, b[k]) for k, v in a.items())
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(close(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, float):
        return isinstance(b, float) and math.isclose(a, b, rel_tol=1.0e-9, abs_tol=2.0e-7)
    return a == b


def recover(edge, raw, finish):
    out = dict(start=raw.positions)
    if finish is None:
        if edge["energy_ev"] or edge["force_norm_ev_a"]:
            raise ValueError("History on excluded pose")
        return out
    hist = np.column_stack([edge["energy_ev"], edge["force_norm_ev_a"]])
    return dict(
        out, force=raw.forces, relaxed=finish.positions, final_force=finish.forces, history=hist
    )


def check(job_id, task, edge, raw, finish, frames, row, cfg, base):
    arrays = recover(edge, raw, finish)
    frame = frames[task["peak"]]
    observed = study.replay(cfg, base, frame, task, row, arrays)
    if not close(observed, row):
        raise ValueError(f"Different force or geometry audit for {job_id}")
    for entry, settled in ((raw, False), (finish, True)):
        if entry is None:
            continue
        obj = relaxed.state(frame, row, arrays, settled=settled)
        info = {k: obj[k] for k in obj if k not in ("positions_angstrom", "forces_ev_a")}
        if info != entry.info:
            raise ValueError("Changed frame or installation")
    expected = package.record(row, frames, job_id, arrays)
    if {k: edge[k] for k in expected} != expected or any(
        edge[k] is not None for k in edge.keys() - expected.keys()
    ):
        raise ValueError("Incorrect summary")


def audit(folder, pin):
    receipt = verify(folder, sha256=pin)
    db = Snapshot(folder, sha256=pin)
    for path in package.SOURCES:
        if digest(path) != digest(db.root / package.provenance(path)):
            raise ValueError("Different source file " + path.name)
    cfg, base, frames = study.inputs()
    book = study.archive(cfg, frames)
    for name, real in zip(("sites", "bonds"), relaxed.reference(), strict=True):
        table = pa.Table.from_batches(list(db.batches(name, "test")))
        if not table.equals(real):
            raise ValueError("Different body, order or mask")
    counts = dict(starts=0, settled=0, force_vectors=0)
    reference = None
    for i, (task, saved, triple) in enumerate(
        zip(study.jobs(cfg, frames), book["records"], relaxed.pairs(db), strict=True)
    ):
        edge, start, final = triple
        check(i, task, edge, start, final, frames, saved["row"], cfg, base)
        if task["mode"] == "anchors":
            reference = start
            counts["starts"] += 1
            counts["force_vectors"] += relaxed.N * int(start.forces is not None)
        elif start is not reference:
            raise ValueError("Unshared initial state")
        if final is not None:
            counts["settled"] += 1
            counts["force_vectors"] += relaxed.N
        if (i + 1) % 100 == 0:
            print("verified", i + 1, flush=True)
    if (
        set(db.counts) != {"contacts", "states", "sites", "bonds"}
        or counts["starts"] != 387
        or db.counts["states"] != {"test": 387 + counts["settled"]}
        or db.counts["contacts"] != {"test": 774}
        or db.counts["sites"] != {"test": relaxed.N}
        or db.counts["bonds"] != {"test": 14810}
    ):
        raise ValueError("Different table coverage")
    return dict(**receipt, **counts, archive=digest(study.REPORT), script=digest(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    report = audit(a.folder, a.sha256)
    if a.out:
        if not a.out.exists():
            atomic_json(a.out, report)
        if study.read(a.out) != report:
            raise ValueError("Different audit")
    print(report)
