"""Recover the two bearing-game decisions and every archived measurement from Parquet."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import bevel_measure as sim
import bevel_package as package
import bevel_play as play
import bevel_transfer as transfer
import bounded_bevel as bounded
import numpy as np
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.snapshot import Snapshot
from nanollm.bevel import data, shafts, study
from nanollm.gears.tournament import fingerprint


def table(db, config, stage="train"):
    split = data.SPLIT.get(stage, stage)
    return pa.Table.from_batches(list(db.batches(config, split, batch_size=4096)))


def check_bearings(cfg, stage, sheet, receipt, previous):
    jobs, meta = sim.plan(cfg, stage, previous)
    if receipt["plan"] != dict(meta, build=receipt["plan"]["build"]) or receipt[
        "context"
    ] != fingerprint(receipt["plan"]):
        raise ValueError("Unrecognized bearing schedule")
    rows = data.decode(sheet, stage)
    if len(rows) != meta["scores"]:
        raise ValueError("Wrong number of measurements")
    start = 0
    for job in jobs:
        batch = rows[start : start + len(job.indices)]
        for i, row in enumerate(batch):
            data.restore(row, trial=job.trial, design=job.program(cfg, i))
        study.reviewed(job, batch, cfg)
        start += len(batch)
    if fingerprint(rows) != receipt["results"]:
        raise ValueError("Changed physical record")
    return rows


def review_choice(cfg, stage, rows, previous, proof, selected):
    indices, values = play.panel(rows)
    expected = (
        play.shortlist(cfg, indices, values)
        if stage == "training"
        else play.select(indices, values, previous)
    )
    record = dict(
        stage=stage,
        protocol=study.PIN,
        script=digest(Path(play.__file__)),
        previous=fingerprint(previous),
        inputs=proof,
        **expected,
    )
    if not play.same(record, selected):
        raise ValueError("Different bearing choice")


def motors(cfg, base, db, spec):
    jobs = list(bounded.agenda(cfg, base))
    if spec["plan"] != dict(bounded.plan(jobs), build=spec["plan"]["build"]):
        raise ValueError("Different torque schedule")
    rows = []
    for stage in bounded.STAGES:
        body = table(db, "motors", stage)
        launches = data.decode(body, stage, gear=cfg["gear"])
        items = [j for j in jobs if j.stage == stage]
        for job, row in zip(items, launches, strict=True):
            data.restore(row, trial=job.trial, design=job.design, motor=job.setting)
            bounded.check(cfg, base, job, row)
        rows.extend(launches)
    if (
        fingerprint(rows) != spec["results"]
        or bounded.continuation(rows) != spec["continuation"]
        or len(rows) != 506
    ):
        raise ValueError("Different torque measurements or continuation")
    return rows


def transferred(db, spec):
    ctx = transfer.settings()
    jobs = list(transfer.schedule(*ctx))
    if spec["plan"] != dict(transfer.plan(jobs), build=spec["plan"]["build"]):
        raise ValueError("Different transfer schedule")
    batches = {
        s: iter(data.decode(table(db, "transfer", s), s, transfer=True)) for s in ctx[0]["panels"]
    }
    rows = []
    for k, t in jobs:
        row = next(batches[t.stage], None)
        if row is None or row["index"] != k:
            raise ValueError("Different transfer settings")
        data.restore(row, trial=t.trial, design=t.design, motor=t.setting)
        rows.append(row)
    if (
        any(next(it, None) is not None for it in batches.values())
        or fingerprint(rows) != spec["results"]
        or transfer.review(ctx, rows) != spec["continuation"]
    ):
        raise ValueError("Unmatched transfer rows")
    return rows


def physical_groups(rows):
    """A positive error on one drawing may coincide with a negative error on another."""
    paths = Counter()
    first = {}
    for r in rows:
        path = data.path_id(r)
        paths[path] += 1
        key = path, r["design"]["input_tube"]
        measured = {k: v for k, v in r.items() if k not in ("index", "case")}
        if first.setdefault(key, measured) != measured:
            raise ValueError("Different outcomes for the same installed gear")
    return paths, len(first)


def check_pose(drawing, row):
    d = row["design"]
    model = study.d.Design(
        study.g.Mount(**d["mount"]), d["phase"], d["input_tube"], d["output_tube"]
    )
    direct = model.positions(row["trial"]["start"] * study.g.PITCH)
    if not np.allclose(direct, drawing.launch(row), atol=5e-11, rtol=0):
        raise ValueError("Different launch coordinates")


def audit(folder, sha):
    receipt = verify(folder, sha256=sha)
    db = Snapshot(folder, sha256=sha)
    src = folder / "provenance"
    files = package.FILES
    if any(digest(src / k) != digest(v) for k, v in files.items()):
        raise ValueError("Different calibration or upstream records")
    cfg, base = bounded.settings()
    sites, bonds = data.pieces()
    expected = {
        "sites": sites,
        "bonds": bonds,
        "designs": data.designs(base),
        "supports": shafts.table(shafts.load()),
    }
    if any(not v.equals(table(db, k)) for k, v in expected.items()):
        raise ValueError("Changed drawing, design grid or bearing scans")
    sizes = {k: {"train": len(v)} for k, v in expected.items()}
    sizes["bearings"] = {}
    sizes["motors"] = {}
    records = sim.read(src / "sources.json")
    previous = None
    paths = set()
    drawing = data.Drawing(db)
    for stage in study.STAGES:
        sheet = table(db, "bearings", stage)
        proof = records["bearings"][stage]
        plan = src / f"bevel-{stage}.json"
        if proof["source"] != digest(plan):
            raise ValueError("Different stage record")
        rows = check_bearings(base, stage, sheet, sim.read(plan), previous)
        for row in (rows[0], rows[len(rows) // 2], rows[-1]):
            check_pose(drawing, row)
        origins, distinct = physical_groups(rows)
        if stage == "training" and (
            Counter(origins.values()) != {32: 828, 64: 72} or distinct != 28800
        ):
            raise ValueError("Unexpected repeated installation in training")
        paths.update(origins)
        sizes["bearings"][data.SPLIT.get(stage, stage)] = len(rows)
        if stage in ("training", "validation"):
            tag = "shortlist" if stage == "training" else "selection"
            selection = sim.read(src / f"bevel-{tag}.json")
            review_choice(base, stage, rows, previous, proof, selection)
            previous = selection
    runs = motors(cfg, base, db, records["motors"])
    for r in runs:
        check_pose(drawing, r)
        split = data.SPLIT.get(r["stage"], r["stage"])
        sizes["motors"][split] = sizes["motors"].get(split, 0) + 1
    n = len({data.path_id(r) for r in runs})
    more = transferred(db, records["transfer"])
    sizes["transfer"] = dict(Counter(r["stage"] for r in more))
    for r in more:
        check_pose(drawing, r)
    transfer.baseline(transfer.settings(), runs)
    if (
        n != len(runs)
        or sizes != db.counts
        or len({data.path_id(r) for r in more + runs}) != 1018
        or records["transfer"]["plan"]["build"] != records["motors"]["plan"]["build"]
    ):
        raise ValueError("Repeated torque launch or unexpected dataset table")
    return dict(
        **receipt,
        bearing_paths=len(paths),
        registrations=sum(sizes["bearings"].values()),
        winner=previous["winner"],
        motors=n,
        transfer=len(more),
        sources=digest(src / "sources.json"),
        script=digest(Path(__file__)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = audit(args.folder, args.sha256)
    if args.out:
        if not args.out.exists():
            atomic_json(args.out, report)
        if sim.read(args.out) != report:
            raise ValueError("Different audit")
    print(report)
