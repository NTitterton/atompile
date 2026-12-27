"""Publish and independently replay the two 10 fs force-model continuations."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import launch_audit
import launch_package as parent
import numpy as np
import pyarrow as pa
import restart_results as analyze
import restart_work

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import forcecheck, geometry, launch
from nanollm.bevel import launch_checks as ck
from nanollm.bevel import launch_data as data
from nanollm.bevel import restart as r
from nanollm.bevel import restart_data as tables

experiment = analyze.experiment
base = experiment.base
DEST = Path("artifacts/experiments/bevel-restart")
CARD = Path("cards/bevel-restart.md")
REPORT = Path("reports/bevel-restart-dataset.json")
CHECK = Path("reports/bevel-restart-audit.json")
SOURCES = (
    *(p for p in parent.SOURCES if p.parent.name in {"sources", "third_party"}),
    base.PLAN,
    base.FLEX,
    base.SELECTION,
    base.control.PLAN,
    parent.RECEIPT,
    forcecheck.PROTOCOL,
    forcecheck.CALIBRATION,
    r.PLAN,
    analyze.REPORT,
    restart_work.OUTPUT,
)
EXPECTED = dict(sites=10092, bonds=14810, starts=2, runs=8, steps=1208, frames=1208, members=2416)


def sources(path):
    name = path.stem + "-plan.json" if path.parent.name == "configs" else path.name
    return "provenance/" + name


def metadata(job, item, n, m):
    count = job.steps + 1
    return dict(
        run=job.name,
        parent=job.run,
        stage="restart",
        assembly="shifted",
        program=59,
        start="refined",
        source_time_ps=1.0,
        load_pn_nm=810 if job.run.endswith("forward") else -810,
        method=job.model,
        force_model=tables.LABELS[job.model],
        step_fs=job.step_fs,
        frame_start=n,
        sample_start=n,
        frames=count,
        samples=count,
        steps_per_block=1,
        member_start=m if job.model == "ensemble" else None,
        member_rows=4 * count if job.model == "ensemble" else 0,
        trace_sha256=item["check"]["trace"],
        data_sha256=item["outcome"]["data_sha256"],
        start_sha256=item["outcome"]["restart_sha256"],
    )


def encode(meta, step, row, stored, field, proof):
    x, v = stored["x"], stored["v"]
    e, f = field.average()
    key = ck.hash_arrays(x, v, f)
    if e != row[5] or row[0] != step * (meta["step_fs"] / 1000):
        raise ValueError("Disconnected motion record")
    frame = dict(
        run=meta["run"],
        block=step,
        step=step,
        time_ps=row[0],
        stage=meta["stage"],
        assembly=meta["assembly"],
        program=meta["program"],
        start=meta["start"],
        load_pn_nm=meta["load_pn_nm"],
        energy_ev=e,
        positions_angstrom=x.ravel(),
        velocities_angstrom_ps=v.ravel(),
        forces_ev_a=f.ravel(),
        sha256=key,
        evidence=proof,
    )
    members = []
    if meta["method"] == "ensemble":
        for i in range(4):
            members.append(
                dict(
                    run=meta["run"],
                    step=step,
                    member=i,
                    energy_ev=field.energy[i],
                    charge_e=field.charge[i],
                    forces_ev_a=field.force[i].ravel(),
                    frame_sha256=key,
                )
            )
    return frame, members


def write_branch(pkg, meta, frames, part):
    block = []
    extra = []
    trace = []

    def flush(part):
        parent.store(pkg, "frames", pa.Table.from_pylist(block, schema=data.CHECKPOINT), part)
        if extra:
            parent.store(pkg, "members", pa.Table.from_pylist(extra, schema=tables.MEMBERS), part)
        block.clear()
        extra.clear()
        return part + 1

    for k, (field, row, stored, proof) in enumerate(frames):
        frame, members = encode(meta, k, row, stored, field, proof)
        block.append(frame)
        extra.extend(members)
        trace.append(row)
        if len(block) == 16:
            part = flush(part)
    if block:
        part = flush(part)
    a = np.array(trace)
    if len(trace) != meta["frames"] or ck.hash_arrays(a) != meta["trace_sha256"]:
        raise ValueError("Missing or changed trace")
    parent.store(pkg, "steps", parent.trace_table(meta["run"], a), part)
    return part


def encode_start(name, values):
    return dict(
        run=name, sha256=analyze.source(values), **{k: v.ravel() for k, v in values.items()}
    )


def write(pkg, report, root):
    for key, table in zip(("sites", "bonds"), data.reference(), strict=True):
        parent.store(pkg, key, table)
    starts = []
    for run in r.settings()["runs"]:
        doc, _, values = base.get(root / "starts" / (run + ".json"))
        if doc != dict(plan=r.PIN, run=run, launch_sha256=report["source"]):
            raise ValueError("Changed start")
        starts.append(encode_start(run, values))
    parent.store(pkg, "starts", pa.Table.from_pylist(starts, schema=tables.STARTS))
    runs = []
    n = m = part = 0
    for job in r.jobs():
        item = report["runs"][job.name]
        meta = metadata(job, item, n, m)

        def stream(branch=job):
            for _, _, field, row, stored, proof in experiment.walk(root, branch):
                yield field, row, stored, proof

        part = write_branch(pkg, meta, stream(), part)
        runs.append(meta)
        n += meta["frames"]
        m += meta["member_rows"]
        print("Stored", job.name, flush=True)
    parent.store(pkg, "runs", pa.Table.from_pylist(runs))


def inputs(db):
    values = {}
    for batch in db.batches("starts", "train"):
        if not batch.schema.equals(tables.STARTS):
            raise ValueError("Unexpected initial conditions")
        for i in range(len(batch)):
            scalars = data.row(batch, i)
            record = {k: data.vector(batch, k, i) for k in ("origin", "x", "v", "f")}
            record["reference"] = data.vector(batch, "reference", i, len(launch.COLUMNS))
            if scalars["run"] in values or scalars["sha256"] != analyze.source(record):
                raise ValueError("Changed or repeated start")
            values[scalars["run"]] = record
    if list(values) != r.settings()["runs"]:
        raise ValueError("Different launches")
    return values


def engine(job, initial):
    cfg = base.settings()
    des, cmd = base.parts(cfg, 59)
    matched = next(j for j in base.schedule(cfg) if j.name == job.run)
    trial = base.d.Run(36, matched.load, False, 0.0025)
    return launch.System(initial["origin"], des, trial, cmd, job.dt)


def replay_steps(db, job, system, initial):
    z = data.read_trace(db, job.name)
    trace = np.column_stack([z[k] for k in launch.COLUMNS])
    state = None
    for k, ((frame, field), row) in enumerate(zip(tables.paired(db, job.name), trace, strict=True)):
        if (
            frame.step != k
            or frame.time_ps != row[0]
            or frame.energy_ev != row[5]
            or frame.time_ps != k * job.dt
        ):
            raise ValueError("Frame not aligned to scalar history")
        state, _ = experiment.advance(system, initial, state, lambda x, f=field: f)
        stored = dict(x=frame.positions, v=frame.velocities, angle=row[1:3], rate=row[3:5])
        r.compare_step(system, state, row, stored)
        yield field, row, stored


def replay(db, report):
    values = inputs(db)
    records = [r for batch in db.batches("runs", "train") for r in batch.to_pylist()]
    n = m = 0
    ends = {}
    for job, meta in zip(r.jobs(), records, strict=True):
        item = report["runs"][job.name]
        if metadata(job, item, n, m) != meta:
            raise ValueError("Changed offsets or model")
        initial = values[job.run]
        system = engine(job, initial)
        result, end = analyze.summarize(
            job, system, initial, replay_steps(db, job, system, initial)
        )
        if not launch_audit.close(item["outcome"], result):
            raise ValueError("Different restarted trajectory")
        ends[job.name] = end
        n += meta["frames"]
        m += meta["member_rows"]
        print("Replayed", job.name, flush=True)
    if not launch_audit.close(report["paired"], analyze.contrasts(ends)):
        raise ValueError("Different comparisons")


def totals(counts):
    if counts != {k: dict(train=v) for k, v in EXPECTED.items()}:
        raise ValueError("Missing restart measurements")
    return dict(
        counts=dict(counts),
        trajectories=8,
        frames=1208,
        force_vectors=1208 * data.N,
        member_vectors=2416 * data.N,
        report=digest(analyze.REPORT),
        work=digest(restart_work.OUTPUT),
        builder=digest(Path(__file__)),
        reader=digest(Path(tables.__file__)),
    )


def locked():
    report = base.read(analyze.REPORT)
    if (
        report["analysis"] != digest(Path(analyze.__file__))
        or report["runner"] != experiment.source_tag()
        or report["protocol"] != r.PIN
        or report["source"] != base.read(parent.RECEIPT)["sha256"]
        or report["engines"]["ensemble"] != experiment.bevel_forces.identity(forcecheck.CALIBRATION)
        or report["engines"]["airebo"]["potential"] != base.lammps.POTENTIAL_SHA256
    ):
        raise ValueError("Different measurements or numerical checks")
    return report


def check_work(dest=None, pin=None):
    recorded = base.read(restart_work.OUTPUT)
    replayed = restart_work.study(experiment.ROOT, pin, folder=dest)
    if not launch_audit.close(recorded, replayed):
        raise ValueError("Changed work diagnostics or usage labels")


def build(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    report = locked()
    if not launch_audit.close(analyze.study(experiment.ROOT), report):
        raise ValueError("Different paired results")
    check_work()
    experiment.prepare(experiment.ROOT, experiment.DATA, report["source"], verify=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "snapshot")
        write(pkg, report, experiment.ROOT)
        info = totals(pkg.totals)
        for path in SOURCES:
            pkg.add(path, sources(path))
        pkg.finish(CARD, "AtomPile Bevel Restart", "runs", dict(SOURCE=geometry.RAW))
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
        if digest(p) != digest(db.root / sources(p)):
            raise ValueError("Changed release provenance")
    for key, table in zip(("sites", "bonds"), data.reference(), strict=True):
        if not table.equals(pa.Table.from_batches(list(db.batches(key, "train")))):
            raise ValueError("Different support conditions")
    replay(db, locked())
    check_work(dest, pin)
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
        cli.error("Use --sha256 and optional --verify on audit only")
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
