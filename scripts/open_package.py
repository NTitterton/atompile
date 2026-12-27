"""Publish the prescribed motor histories and replay them from a verified snapshot."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import open_results as study
import pitch_package as prior
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import geometry, launch
from nanollm.bevel import launch_data as data
from nanollm.gears.tournament import fingerprint

exp, base = study.exp, study.base
writer = prior.launch_pkg
reader = prior.reader
DEST = Path("artifacts/experiments/bevel-open-loop")
REPORT = Path("reports/bevel-open-loop-dataset.json")
CHECK = Path("reports/bevel-open-loop-audit.json")
CARD = Path("cards/bevel-open-loop.md")
SOURCES = (*prior.SOURCES, exp.policy.PLAN, study.ARCHIVE, study.REPORT, study.CHECK)
EXPECTED = dict(
    sites=data.N, bonds=14810, relaxations=1, runs=6, steps=1620006, frames=870, intervals=432
)


def provenance(p):
    names = {
        exp.pitch.SETTINGS: "feedback-plan.json",
        exp.policy.PLAN: "plan.json",
        study.REPORT: "outcomes.json",
    }
    return "provenance/" + names.get(p, p.name)


def branch(job):
    return exp.pitch.Branch(job.parent.source, job.method, job.parent.blocks)


def metadata(cfg, job, item, source, frames, samples):
    row = prior.metadata(cfg, branch(job), item, source, frames, samples)
    gain = row.pop("gain")
    return {
        **row,
        "parent_run": job.parent.name,
        "donor_run": job.donor,
        "inherited_blocks": job.start,
        "switch_ps": job.branch / 4,
        "original_torque_ev": item["prior_torque_ev"],
        "reference_gain": gain,
    }


def intervals(job, item):
    rows = prior.intervals(branch(job), item)
    for i, row in enumerate(rows):
        row["scheduled"] = job.method == "constant" or i >= exp.policy.SWITCH
    return rows


def inputs():
    raw = study.read()
    replay = base.read(study.CHECK)
    stats = replay["summary"]
    summary = study.summarize(raw)
    if (
        replay["observations"] != fingerprint(raw)
        or stats["states"] != EXPECTED["frames"]
        or any(not 0 <= stats[k] <= 2e-6 for k in ("energy_ev", "force_ev_a"))
        or summary["inherited_samples"] + summary["extra_steps"] != EXPECTED["steps"]
        or summary != base.read(study.REPORT)
    ):
        raise ValueError("Verify all frame and torque records first")
    _, starts = prior.verified_inputs()
    return raw, starts


def encode(pkg, job, item, i, root, original, histories):
    label = prior.label(branch(job))
    frames = []
    chunks = []
    for k, (doc, key, arrays) in enumerate(study.chain(root, original, histories, job)):
        if key != item["frames"][k]["proof"]:
            raise ValueError("Changed restart chain")
        path = study.file(root, original, histories, job, k)
        z = arrays["trace"]
        frames.append(writer.frame(label, k, doc, z[-1, 0], arrays, base.read(path)["data"]))
        chunks.append(z)
    trace = np.concatenate(chunks)
    if study.ck.hash_arrays(trace) != item["trace"]:
        raise ValueError("Changed scalar samples")
    writer.store(pkg, "frames", pa.Table.from_pylist(frames, schema=data.CHECKPOINT), i)
    writer.store(pkg, "steps", writer.trace_table(job.name, trace), i)


def tables(pkg, raw, starts):
    cfg, parent, _, jobs, _, _ = exp.settings()
    for name, t in zip(("sites", "bonds"), data.reference(), strict=True):
        writer.store(pkg, name, t)
    first = jobs[0].parent
    start = prior.origin(cfg, parent, first, starts, raw)
    a = first.source.assembly
    doc, key, arrays = base.get(base.seed_path(base.ROOT, a))
    if doc != start["info"] or key != start["proof"]:
        raise ValueError("Changed unheated mounting")
    row = writer.relaxation(a, start, arrays)
    writer.store(pkg, "relaxations", pa.Table.from_pylist([row], schema=data.RELAXED))
    runs = []
    windows = []
    f = t = 0
    for i, job in enumerate(jobs):
        item = raw["records"][job.name]
        encode(pkg, job, item, i, exp.ROOT, base.ROOT, exp.pitch.ROOT)
        row = metadata(cfg, job, item, raw["origin"], f, t)
        runs.append(row)
        windows.extend(intervals(job, item))
        f += row["frames"]
        t += row["samples"]
        print(job.name, f, t, flush=True)
    writer.store(pkg, "runs", prior.run_table(runs))
    writer.store(pkg, "intervals", pa.Table.from_pylist(windows))


def replay(db, raw, starts):
    cfg, parent, meta, jobs, book, tables = exp.settings()
    source = prior.starting_point(db, cfg, parent, jobs[0].parent, starts, raw)
    run_table = pa.Table.from_batches(list(db.batches("runs", "train")))
    runs = run_table.to_pylist()
    if not prior.run_table(runs).equals(run_table):
        raise ValueError("Unexpected run schema")
    records = {}
    windows = []
    f = t = 0
    for job, row in zip(jobs, runs, strict=True):
        item = raw["records"][job.name]
        if row != metadata(cfg, job, item, raw["origin"], f, t):
            raise ValueError("Wrong intervention, timing or reference")
        system, state, key = reader.setup(cfg, job.parent.source, source, {})
        initial = (system, state, key, source["info"]["build"])
        z = data.read_trace(db, job.name)
        trace = np.column_stack([z[col] for col in launch.COLUMNS])
        blocks = reader.blocks(db, prior.label(branch(job)), row, trace)
        rec = study.walk(
            cfg,
            parent,
            meta,
            job,
            initial,
            blocks,
            None,
            book,
            tables[job.name],
            row["original_torque_ev"],
        )
        records[job.name] = rec
        windows.extend(intervals(job, rec))
        f += row["frames"]
        t += row["samples"]
        print(job.name, f, t, flush=True)
    result = dict(origin=source["key"], host=source["info"]["build"], plan=meta, records=records)
    exp.previous.checks(raw, result)
    if not study.audit.close(
        study.summarize(raw)["comparison"], study.summarize(result)["comparison"]
    ):
        raise ValueError("Changed torque comparisons")
    measured = [v for batch in db.batches("intervals", "train") for v in batch.to_pylist()]
    if not study.audit.close(windows, measured):
        raise ValueError("Changed applied command or response")


def totals(counts):
    if counts != {k: dict(train=n) for k, n in EXPECTED.items()}:
        raise ValueError("Truncated prescribed drive release")
    return dict(
        counts=dict(counts),
        trajectories=EXPECTED["runs"],
        frames=EXPECTED["frames"],
        samples=EXPECTED["steps"],
        force_vectors=EXPECTED["frames"] * data.N,
        intervals=EXPECTED["intervals"],
        archive=digest(study.ARCHIVE),
        script=digest(Path(__file__)),
        reader=digest(Path(data.__file__)),
    )


def build(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    raw, starts = inputs()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "snapshot")
        tables(pkg, raw, starts)
        info = totals(pkg.totals)
        for p in SOURCES:
            pkg.add(p, provenance(p))
        pkg.finish(
            CARD,
            "AtomPile Bevel Open Loop",
            "runs",
            dict(SOURCE=geometry.RAW, VECTORS=f"{info['force_vectors']:,}"),
        )
        result = verify(pkg.path, sha256=digest(pkg.path / "manifest.json"))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        pkg.path.rename(dest)
    return dict(**result, **info)


def check(dest, pin):
    result = verify(dest, sha256=pin)
    db = Snapshot(dest, sha256=pin)
    info = totals(db.counts)
    for p in SOURCES:
        if digest(p) != digest(db.root / provenance(p)):
            raise ValueError("Changed source " + p.name)
    for name, table in zip(("sites", "bonds"), data.reference(), strict=True):
        if not pa.Table.from_batches(list(db.batches(name, "train"))).equals(table):
            raise ValueError("Changed assembly")
    replay(db, *inputs())
    return dict(**result, **info)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("build", "audit"))
    cli.add_argument("--dest", type=Path, default=DEST)
    cli.add_argument("--sha256")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    if (a.command == "audit") != bool(a.sha256) or a.command == "build" and a.verify:
        cli.error("Use --sha256 and optional --verify for audit only")
    out = a.out or (REPORT if a.command == "build" else CHECK)
    if not a.verify and (out.exists() or out.is_symlink()):
        cli.error("Choose a new receipt")
    obj = build(a.dest) if a.command == "build" else check(a.dest, a.sha256)
    if a.verify:
        if base.read(out) != obj:
            raise ValueError("Different audit")
    else:
        atomic_json(out, obj)
    print(obj["sha256"], obj["counts"])


if __name__ == "__main__":
    main()
