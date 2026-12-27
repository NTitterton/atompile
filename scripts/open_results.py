"""Rebuild and compare the constant and exchanged torque histories for program 59."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

import bevel_open as exp
import numpy as np

from atompile.fetch import digest
from nanollm.bevel import drive_response as response
from nanollm.bevel import launch_checks as ck
from nanollm.bevel import pitch
from nanollm.gears.tournament import fingerprint, save

base, policy = exp.base, exp.policy
audit = exp.previous.audit
REPORT = Path("reports/bevel-open-loop.json")
ARCHIVE = Path("reports/bevel-open-loop-runs.json.gz")
CHECK = Path("reports/bevel-open-loop-replay.json")


def file(root, original, histories, job, k):
    if k <= job.start:
        return exp.source_path(original, histories, job, k)
    return base.block_path(root, job, k)


def chain(root, original, histories, job):
    for k in range(job.parent.blocks + 1):
        yield base.get(file(root, original, histories, job, k))


def identity(job, k, parent, meta, code):
    if k > job.start:
        return code, asdict(job)
    if k <= job.parent.start:
        return parent, asdict(job.parent.source)
    return meta["histories"], asdict(job.parent)


def walk(cfg, parent, meta, job, initial, items, forces, book, table, previous_command):
    system, first, previous, build = initial
    code = fingerprint(meta)
    src = job.parent.source
    reference = book[job.parent.name]
    des, _ = base.parts(cfg, src.program)
    frames = []
    traces = []
    for k, (doc, key, arrays) in enumerate(items):
        tag, branch = identity(job, k, parent, meta, code)
        header = dict(plan=tag, job=branch, build=build, block=k, previous=previous)
        state = exp.pitch.validate(system, src, k, header, doc, arrays, first)
        z = arrays["trace"]
        if k == 0:
            ck.check_start(system, state, first)
        system.check(state, spinning=True)
        policy.verify_trace(z, exp.COLUMNS, system, table, k, original=k <= job.branch)
        if k <= job.start and key != reference["frames"][k]["proof"]:
            raise ValueError("Unmatched inherited checkpoint")
        if k <= job.branch:
            response.overlap(
                arrays,
                reference["frames"][k]["checksum"],
                previous_command if k == job.branch else None,
            )
        stats = ck.check_state(system, state, z, design=des)
        if forces is not None:
            forces(f"{job.name}-{k:03d}", state.x, state.potential, state.f)
        traces.append(z)
        frames.append(dict(proof=key, again=doc["reload_error"], **stats))
        previous = key
    if len(frames) != job.parent.blocks + 1:
        raise ValueError("Incomplete trajectory")
    joined = np.concatenate(traces)
    metrics = response.measure(system, joined, table)
    return dict(
        prior_torque_ev=previous_command,
        frames=frames,
        trace=ck.hash_arrays(joined),
        metrics=metrics,
    )


def run(root, original, histories, forces):
    cfg, parent, meta, jobs, book, tables = exp.settings()
    if base.read(root / "run.json") != meta:
        raise ValueError("Unexpected history")
    earlier = exp.previous.read()
    records = {}
    for job in jobs:
        start = base.start(cfg, original, job.parent.source, parent, native=False)
        if start[2] != earlier["origin"] or start[3] != earlier["host"]:
            raise ValueError("Changed host or stationary mounting")
        folder = root / job.name
        n = job.parent.blocks - job.start
        if any(len(list(folder.glob("*." + suffix))) != n for suffix in ("json", "npz")):
            raise ValueError("Missing or extra checkpoints")
        prior, _, _ = exp.before(original, histories, job, job.branch, book)
        previous_command = prior["state"]["command"]
        records[job.name] = walk(
            cfg,
            parent,
            meta,
            job,
            start,
            chain(root, original, histories, job),
            forces,
            book,
            tables[job.name],
            previous_command,
        )
        print(job.name, records[job.name]["metrics"]["full"]["mae"]["output"], flush=True)
    return dict(origin=earlier["origin"], host=earlier["host"], plan=meta, records=records)


def summarize(raw):
    _, _, meta, jobs, book, tables = exp.settings()
    parent = exp.previous.read()
    records = raw["records"]
    if (
        raw["plan"] != meta
        or raw["host"] != parent["host"]
        or raw["origin"] != parent["origin"]
        or set(records) != {j.name for j in jobs}
    ):
        raise ValueError("Incomplete treatment set")
    summaries = {}
    total = 0
    inherited = 0
    for job in jobs:
        item = records[job.name]
        frames = item["frames"]
        metrics = item["metrics"]
        rows = metrics["intervals"]
        if (
            len(rows) != policy.COUNT
            or len(frames) != job.parent.blocks + 1
            or [w["command"] for w in rows] != list(tables[job.name][:-1])
            or [w["time_ps"] for w in rows] != [0.5 * i for i in range(policy.COUNT)]
            or metrics["full"] != pitch.reduce(rows)
            or metrics["before"] != pitch.reduce(rows[: policy.SWITCH])
            or metrics["after"] != pitch.reduce(rows[policy.SWITCH :])
        ):
            raise ValueError("Changed windows or torque levels")
        reference = book[job.parent.name]
        if not audit.close(
            frames[: job.start + 1], reference["frames"][: job.start + 1]
        ) or not audit.close(
            rows[: job.branch // 2], reference["metrics"]["intervals"][: job.branch // 2]
        ):
            raise ValueError("Changed observations before the intervention")
        q = {k: v for k, v in metrics.items() if k != "intervals"}
        q["parent"] = job.parent.name
        q["donor"] = job.donor
        q["switch_ps"] = job.branch / 4
        q["contacts"] = dict(
            warnings=[k for k, f in enumerate(frames) if f["exclusions"]],
            lost=max(f["lost"] for f in frames),
            cross=max(f["inter_piece"] for f in frames),
            inner=max(f["inner_extra"] for f in frames),
            gap=min(f["min_ratio"] for f in frames),
            largest_discrepancy_nn=max(f["max_pair_error_nn"] for f in frames),
        )
        summaries[job.name] = q
        total += (job.parent.blocks - job.start) * job.parent.source.count
        inherited += job.start * job.parent.source.count + 1
    if total != policy.settings()["additional_steps"]:
        raise ValueError("Unequal simulation budget")
    return dict(
        plan=fingerprint(meta),
        origin=raw["origin"],
        trajectories=fingerprint(raw),
        extra_steps=total,
        inherited_samples=inherited,
        frames=sum(len(r["frames"]) for r in records.values()),
        results=summaries,
        comparison=response.comparison(records, book),
        sources={
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(response.__file__),
                Path(ck.__file__),
                Path(pitch.__file__),
            )
        },
    )


def read():
    return exp.previous.read(ARCHIVE)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=exp.ROOT)
    cli.add_argument("--original", type=Path, default=base.ROOT)
    cli.add_argument("--histories", type=Path, default=exp.pitch.ROOT)
    cli.add_argument(
        "--recompute", type=Path, help="Independently evaluate every saved force and energy"
    )
    cli.add_argument("--verify", action="store_true")
    cli.add_argument(
        "--read",
        action="store_true",
        help="Reconstruct the comparisons using the published measurements",
    )
    a = cli.parse_args()
    if a.read and a.recompute:
        cli.error("Recomputing the forces requires the trajectory folders")
    if a.read:
        raw = read()
    else:
        forces = audit.Forces() if a.recompute else None
        actual = run(a.root, a.original, a.histories, forces)
        if not a.verify and not ARCHIVE.exists():
            data = gzip.compress(
                json.dumps(actual, allow_nan=False, separators=(",", ":")).encode(), mtime=0
            )
            with ARCHIVE.open("xb") as fp:
                fp.write(data)
        raw = read()
        exp.previous.checks(raw, actual)
        if forces is not None:
            save(a.recompute, dict(summary=forces.summary(), observations=fingerprint(raw)))
    report = summarize(raw)
    if a.read or a.verify:
        if report != base.read(REPORT):
            raise ValueError("Different open-loop measurements")
    else:
        save(REPORT, report)
    print(REPORT, digest(REPORT), report["comparison"]["constant"]["refined"]["mean_output_mae"])


if __name__ == "__main__":
    main()
