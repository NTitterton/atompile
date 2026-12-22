"""Regrade all flexible launches using the released Parquet tables alone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bevel_launch as experiment
import launch_audit as audit
import launch_package as package
import launch_results as results
import numpy as np
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.snapshot import Snapshot
from nanollm.bevel import launch
from nanollm.bevel import launch_data as data


def relaxed(db):
    for batch in db.batches("relaxations", "train", batch_size=1):
        if not batch.schema.equals(data.RELAXED):
            raise ValueError("Unexpected stationary frame layout")
        for i in range(len(batch)):
            row = data.row(batch, i)
            arrays = {
                k: data.vector(batch, k, i) for k in ("start", "force", "relaxed", "final_force")
            }
            arrays["history"] = data.vector(batch, "history", i, cols=2)
            yield row, arrays


def blocks(db, job, meta, trace):
    offset = 0
    expected = meta["frame_start"]
    length = meta["frames"]
    for batch in db.batches("frames", "train", offset=expected, take=length, batch_size=4):
        if not batch.schema.equals(data.CHECKPOINT):
            raise ValueError("Unexpected frame schema")
        for i in range(len(batch)):
            r = data.row(batch, i)
            x = data.Frame.read(batch, i)
            record = json.loads(r["evidence"])
            key = experiment.fingerprint(record)
            info = record["info"]
            if set(record) != {"info", "data"} or not isinstance(record["data"], str):
                raise ValueError("Unexpected checkpoint metadata")
            n = 1 if offset == 0 else job.count
            rows = trace[offset : offset + n]
            if len(rows) != n or x.step != offset + n - 1 or x.time_ps != rows[-1, 0]:
                raise ValueError("Frame and samples disagree")
            k = offset // job.count if offset == 0 else (offset - 1) // job.count + 1
            arrays = dict(
                x=x.positions,
                v=x.velocities,
                f=x.forces,
                angle=rows[-1, 1:3],
                rate=rows[-1, 3:5],
                trace=rows,
            )
            expected_row = package.frame(job, k, info, rows[-1, 0], arrays, record["data"])
            if any(v != expected_row[name] for name, v in r.items()):
                raise ValueError("Different checkpoint labels")
            yield info, key, arrays
            offset += n
    if offset != len(trace):
        raise ValueError("Unused steps")


def setup(cfg, job, source, heats):
    info = source["info"]
    p = next(p for p in cfg["programs"] if p["assembly"] == job.assembly) if job.heat else None
    d, m = experiment.parts(cfg, p["id"] if p is not None else job.program)
    duty = cfg["duty"]
    q = experiment.d.Run(
        duty["pitch_ps"], job.load or duty["load_pn_nm"][0], False, duty["rigid_step_fs"] / 1000
    )
    dt = next(s["step_fs"] for s in cfg["setups"] if s["name"] == job.preparation) / 1000
    s = launch.System(source["x"], d, q, m, dt)
    parent = source["key"]
    if job.seed and not job.heat:
        parent, state = heats[job.assembly, job.seed]
        initial = s.start(state.x, state.v, state.potential, state.f, spinning=True)
    else:
        initial = s.start(
            source["x"],
            np.zeros_like(source["x"]),
            info["minimization"]["final_ev"],
            source["f"],
            spinning=not job.heat,
        )
    return s, initial, parent


def recover(db, cfg, book):
    starts = {}
    sources = {}
    tag = experiment.fingerprint(experiment.spec(cfg))
    for a, (row, arrays) in zip(cfg["assemblies"], relaxed(db), strict=True):
        item = book["starts"][a]
        actual = audit.seed(cfg, a, tag, item["info"], item["proof"], arrays, None)
        if row != {
            k: v
            for k, v in package.relaxation(a, actual, arrays).items()
            if not isinstance(v, np.ndarray)
        }:
            raise ValueError("Starting geometry or release energy differs")
        starts[a] = actual
        sources[a] = dict(
            x=arrays["relaxed"], f=arrays["final_force"], info=actual["info"], key=actual["proof"]
        )
    runs = {}
    heaters = {}
    first = offset = 0
    metas = [r for batch in db.batches("runs", "train") for r in batch.to_pylist()]
    for job, meta in zip(experiment.schedule(cfg), metas, strict=True):
        expected = book["runs"][job.name]
        if meta != package.metadata(cfg, job, expected, first, offset):
            raise ValueError("Different launch conditions or offsets")
        system, initial, parent = setup(cfg, job, sources[job.assembly], heaters)
        trace = data.read_trace(db, job.name)
        stream = blocks(db, job, meta, np.column_stack([trace[k] for k in launch.COLUMNS]))
        if job.heat:
            stream = list(stream)
            info, key, arrays = stream[-1]
            heaters[job.assembly, job.seed] = key, experiment.unpack(info, arrays)
        observed = audit.trajectory(
            cfg,
            job,
            system,
            initial,
            parent,
            sources[job.assembly]["info"]["build"],
            tag,
            stream,
            None,
        )
        if not audit.close(expected, observed):
            raise ValueError(f"Changed flexible motion in {job.name}")
        runs[job.name] = observed
        first += meta["frames"]
        offset += meta["samples"]
        print(job.name, first, offset, flush=True)
    rebuilt = audit.document(cfg, experiment.spec(cfg), starts, runs)
    if not audit.close(book, rebuilt):
        raise ValueError("Different reference motion")
    left, _ = results.summarize(cfg, book)
    right, _ = results.summarize(cfg, rebuilt)
    if not audit.close(left, right):
        raise ValueError("Changed numerical comparisons")
    return dict(frames=first, force_vectors=first * data.N, samples=offset, trajectories=len(runs))


def check(folder, pin):
    receipt = verify(folder, sha256=pin)
    db = Snapshot(folder, sha256=pin)
    for path in package.SOURCES:
        if digest(path) != digest(db.root / package.provenance(path)):
            raise ValueError("Different upstream record " + path.name)
    for name, real in zip(("sites", "bonds"), data.reference(), strict=True):
        if not pa.Table.from_batches(list(db.batches(name, "train"))).equals(real):
            raise ValueError("Changed original atoms or bonds")
    expected = dict(sites=data.N, bonds=14810, relaxations=3, runs=46, steps=2280046, frames=1510)
    if db.counts != {k: dict(train=v) for k, v in expected.items()}:
        raise ValueError("Incomplete launch tables")
    info = recover(db, experiment.settings(), audit.read())
    return dict(**receipt, **info, archive=digest(audit.ARCHIVE), script=digest(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    obj = check(args.folder, args.sha256)
    if args.out:
        if args.out.exists() and experiment.read(args.out) != obj:
            raise ValueError("Choose a new audit filename")
        atomic_json(args.out, obj)
    print(obj["sha256"], obj["frames"], obj["samples"])
