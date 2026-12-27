"""Check every flexible transmission interval and pair the two motor policies."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

import bevel_pitch as exp
import launch_audit as audit
import numpy as np

from atompile.fetch import digest
from nanollm.bevel import launch_checks as ck
from nanollm.bevel import pitch
from nanollm.gears.tournament import fingerprint, save

base = exp.base
REPORT = Path("reports/bevel-pitch.json")
ARCHIVE = Path("reports/bevel-pitch-runs.json.gz")
CHECK = Path("reports/bevel-pitch-replay.json")


def chain(root, original, branch):
    for k in range(branch.blocks + 1):
        if k <= branch.start:
            p = base.block_path(original, branch.source, k)
        else:
            p = exp.path(root, branch, k)
        yield base.get(p)


def walk(cfg, parent, meta, job, initial, items, forces, *, original=None):
    system, first, previous, build = initial
    code = fingerprint(meta)
    des, _ = base.parts(cfg, job.source.program)
    trace = []
    frames = []
    for k, (doc, key, arrays) in enumerate(items):
        tag = parent if k <= job.start else code
        branch = job.source if k <= job.start else job
        header = dict(plan=tag, job=asdict(branch), build=build, block=k, previous=previous)
        state = exp.validate(system, job.source, k, header, doc, arrays, first)
        z = arrays["trace"]
        if k == 0:
            ck.check_start(system, state, first)
        elif original is not None:
            exp.overlap(original, job, k, state, z)
        stats = ck.check_state(system, state, z, design=des)
        if forces is not None:
            forces(f"{job.name}-{k:03d}", state.x, state.potential, state.f)
        frames.append(dict(proof=key, again=doc["reload_error"], **stats))
        trace.append(z)
        previous = key
    if len(frames) != job.blocks + 1:
        raise ValueError("Truncated chain")
    joined = np.concatenate(trace)
    if job.method == "instant":
        ck.check_trace(system, joined, False)
    result = pitch.analyze(system, joined, job.method)
    return dict(frames=frames, trace=ck.hash_arrays(joined), metrics=result)


def run(root, original, forces):
    cfg, parent, meta, jobs = exp.conditions()
    if base.read(root / "run.json") != meta:
        raise ValueError("Changed experiment")
    origins = set()
    builds = []
    records = {}
    for branch in jobs:
        j = branch.source
        initial = base.start(cfg, original, j, parent, native=False)
        origins.add(initial[2])
        builds.append(initial[3])
        folder = root / branch.name
        n = branch.blocks - branch.start
        if len(list(folder.glob("*.json"))) != n or len(list(folder.glob("*.npz"))) != n:
            raise ValueError("Incomplete checkpoint set")
        value = walk(
            cfg,
            parent,
            meta,
            branch,
            initial,
            chain(root, original, branch),
            forces,
            original=original,
        )
        records[branch.name] = value
        print(branch.name, value["metrics"]["full"]["mae"]["output"], flush=True)
    if len(origins) != 1 or any(b != builds[0] for b in builds):
        raise ValueError("Unpaired starting assemblies")
    return dict(origin=origins.pop(), host=builds[0], plan=meta, records=records)


def summarize(raw):
    _, _, meta, schedule = exp.conditions()
    table = raw["records"]
    if raw["plan"] != meta or set(table) != {j.name for j in schedule}:
        raise ValueError("Incomplete comparison")
    summaries = {}
    total = 0
    for task in schedule:
        item = table[task.name]
        metrics = item["metrics"]
        windows = metrics["intervals"]
        saved = item["frames"]
        if (
            len(windows) != 72
            or len(saved) != 145
            or pitch.reduce(windows) != metrics["full"]
            or pitch.reduce(windows[:18]) != metrics["opening"]
            or pitch.reduce(windows[18:]) != metrics["continuation"]
            or [q["time_ps"] for q in windows] != [i * 0.5 for i in range(72)]
        ):
            raise ValueError("Inconsistent controller or trajectory summary")
        total += (task.blocks - task.start) * task.source.count
        q = {k: v for k, v in metrics.items() if k != "intervals"}
        q["contacts"] = dict(
            warnings=[k for k, f in enumerate(saved) if f["exclusions"]],
            lost=max(f["lost"] for f in saved),
            cross=max(f["inter_piece"] for f in saved),
            inner=max(f["inner_extra"] for f in saved),
            gap=min(f["min_ratio"] for f in saved),
            largest_discrepancy_nn=max(f["max_pair_error_nn"] for f in saved),
        )
        summaries[task.name] = q
    return dict(
        plan=fingerprint(meta),
        origin=raw["origin"],
        trajectories=fingerprint(raw),
        extra_steps=total,
        frames=sum(len(u["frames"]) for u in table.values()),
        results=summaries,
        comparison=pitch.compare(summaries),
        sources={
            p.name: digest(p) for p in (Path(__file__), Path(ck.__file__), Path(pitch.__file__))
        },
    )


def checks(data, actual):
    if (
        actual["plan"] != data["plan"]
        or data["origin"] != actual["origin"]
        or data["host"] != actual["host"]
    ):
        raise ValueError("Unexpected origin or schedule")
    if not audit.close(data["records"], actual["records"]):
        raise ValueError("Different arrays or trajectory comparison")


def read(path=ARCHIVE):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=exp.ROOT)
    cli.add_argument("--original", type=Path, default=base.ROOT)
    cli.add_argument(
        "--recompute", type=Path, help="Save an independent LAMMPS evaluation of every frame"
    )
    cli.add_argument("--verify", action="store_true")
    cli.add_argument(
        "--read", action="store_true", help="Review the archived measurements without trajectories"
    )
    a = cli.parse_args()
    if a.read and a.recompute:
        cli.error("Force recomputation requires both trajectory folders")
    if a.read:
        raw = read()
    else:
        forces = audit.Forces() if a.recompute else None
        measured = run(a.root, a.original, forces)
        if not a.verify and not ARCHIVE.exists():
            data = gzip.compress(
                json.dumps(measured, allow_nan=False, separators=(",", ":")).encode(), mtime=0
            )
            with ARCHIVE.open("xb") as fp:
                fp.write(data)
        raw = read()
        checks(raw, measured)
        if forces is not None:
            save(a.recompute, dict(summary=forces.summary(), observations=fingerprint(raw)))
    result = summarize(raw)
    if a.read or a.verify:
        if result != base.read(REPORT):
            raise ValueError("Changed summary")
    else:
        save(REPORT, result)
    print(REPORT, digest(REPORT), result["comparison"]["refined"]["output_mae"])


if __name__ == "__main__":
    main()
