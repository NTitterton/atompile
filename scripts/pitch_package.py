"""Release the full 36 ps trajectories and replay them from Arrow alone."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import check_launch as reader
import launch_audit as audit
import launch_package as launch_pkg
import numpy as np
import pitch_results as study
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import geometry, launch
from nanollm.bevel import launch_checks as ck
from nanollm.bevel import launch_data as data
from nanollm.gears.tournament import fingerprint

exp = study.exp
base = study.base

DEST = Path("artifacts/experiments/bevel-pitch")
CARD = Path("cards/bevel-pitch.md")
REPORT = Path("reports/bevel-pitch-dataset.json")
CHECK = Path("reports/bevel-pitch-audit.json")
SOURCES = (
    *(p for p in launch_pkg.SOURCES if p.parent.name in {"sources", "third_party"}),
    Path("reports/bevel-checks.json"),
    base.PLAN,
    base.FLEX,
    base.SELECTION,
    base.control.PLAN,
    audit.ARCHIVE,
    exp.SETTINGS,
    study.ARCHIVE,
    study.REPORT,
    study.CHECK,
)
EXPECTED = dict(
    sites=data.N, bonds=14810, relaxations=1, runs=8, steps=2160008, frames=1160, intervals=576
)


def provenance(path):
    if path == exp.SETTINGS:
        return "provenance/plan.json"
    if path == study.REPORT:
        return "provenance/outcomes.json"
    return "provenance/" + path.name


@dataclass(frozen=True)
class Label(base.Job):
    method: str

    @property
    def name(self):
        return super().name + "-" + self.method


def label(branch):
    return Label(**{**asdict(branch.source), "blocks": branch.blocks}, method=branch.method)


def metadata(cfg, branch, item, source, first, offset):
    rec = launch_pkg.metadata(
        cfg, label(branch), dict(trace=item["trace"], source=source), first, offset
    )
    return dict(
        **rec,
        method=branch.method,
        parent_run=branch.source.name,
        inherited_blocks=branch.start,
        intervals=len(item["metrics"]["intervals"]),
    )


def intervals(branch, item):
    # Labels at t describe the observation, the command and the following interval.
    return [
        dict(
            run=branch.name,
            method=branch.method,
            start_step=2 * i * branch.source.count,
            end_step=2 * (i + 1) * branch.source.count,
            **row,
        )
        for i, row in enumerate(item["metrics"]["intervals"])
    ]


def verified_inputs():
    raw = study.read()
    replay = base.read(study.CHECK)
    stats = replay["summary"]
    if (
        replay["observations"] != fingerprint(raw)
        or stats["states"] != EXPECTED["frames"]
        or any(not 0 <= stats[k] <= 2e-6 for k in ("energy_ev", "force_ev_a"))
        or study.summarize(raw) != base.read(study.REPORT)
    ):
        raise ValueError("Recompute the pitch forces and comparisons first")
    return raw, audit.read()


def encode(pkg, branch, item, part, root, original):
    label_job = label(branch)
    frames = []
    traces = []
    for k, (doc, key, arrays) in enumerate(study.chain(root, original, branch)):
        if key != item["frames"][k]["proof"]:
            raise ValueError("Changed pitch block")
        path = (
            base.block_path(original, branch.source, k)
            if k <= branch.start
            else exp.path(root, branch, k)
        )
        trace = arrays["trace"]
        frames.append(
            launch_pkg.frame(label_job, k, doc, trace[-1, 0], arrays, base.read(path)["data"])
        )
        traces.append(trace)
    z = np.concatenate(traces)
    if ck.hash_arrays(z) != item["trace"]:
        raise ValueError("Changed speed or energy")
    launch_pkg.store(pkg, "frames", pa.Table.from_pylist(frames, schema=data.CHECKPOINT), part)
    launch_pkg.store(pkg, "steps", launch_pkg.trace_table(branch.name, z), part)


def origin(cfg, parent, first, book, raw):
    starts = book["starts"][first.source.assembly]
    if (
        book["tag"] != parent
        or starts["info"]["build"] != raw["host"]
        or starts["proof"] != raw["origin"]
        or not any(
            p["id"] == first.source.program and p["assembly"] == first.source.assembly
            for p in cfg["programs"]
        )
    ):
        raise ValueError("Different stationary mounting")
    return starts


def run_table(rows):
    """Use the same nullable integer seed as Bevel Launch, including all-unheated panels."""
    runs = pa.Table.from_pylist(rows)
    column = runs.schema.get_field_index("seed")
    if column < 0 or runs.column(column).null_count != len(rows):
        raise ValueError("Expected unheated runs with no thermostat seed")
    return runs.set_column(column, "seed", pa.nulls(len(rows), type=pa.int64()))


def tables(pkg, raw, book):
    cfg, parent, _, jobs = exp.conditions()
    for name, t in zip(("sites", "bonds"), data.reference(), strict=True):
        launch_pkg.store(pkg, name, t)
    start = origin(cfg, parent, jobs[0], book, raw)
    a = jobs[0].source.assembly
    doc, key, arrays = base.get(base.seed_path(base.ROOT, a))
    if doc != start["info"] or key != start["proof"]:
        raise ValueError("Changed stationary mounting")
    row = launch_pkg.relaxation(a, start, arrays)
    launch_pkg.store(pkg, "relaxations", pa.Table.from_pylist([row], schema=data.RELAXED))
    rows = []
    commands = []
    f = t = 0
    for i, b in enumerate(jobs):
        item = raw["records"][b.name]
        encode(pkg, b, item, i, exp.ROOT, base.ROOT)
        r = metadata(cfg, b, item, raw["origin"], f, t)
        rows.append(r)
        commands.extend(intervals(b, item))
        f += r["frames"]
        t += r["samples"]
        print(b.name, f, t, flush=True)
    launch_pkg.store(pkg, "runs", run_table(rows))
    launch_pkg.store(pkg, "intervals", pa.Table.from_pylist(commands))


def starting_point(db, cfg, parent, job, book, raw):
    record = origin(cfg, parent, job, book, raw)
    a = job.source.assembly
    ((row, arrays),) = reader.relaxed(db)
    start = audit.seed(cfg, a, parent, record["info"], record["proof"], arrays, None)
    if not audit.close(start, record) or row != {
        k: v
        for k, v in launch_pkg.relaxation(a, start, arrays).items()
        if not isinstance(v, np.ndarray)
    }:
        raise ValueError("Unexpected minimized coordinates")
    return dict(
        x=arrays["relaxed"], f=arrays["final_force"], info=start["info"], key=start["proof"]
    )


def initial_motion(frames):
    """Identify the first interval, allowing only a new command at its endpoint."""
    for k, (_, _, a) in enumerate(frames):
        if k <= 2:
            z = a["trace"].copy()
            if k == 2:
                z[-1, launch.COLUMNS.index("command_ev")] = 0.0
            yield ck.hash_arrays(a["x"], a["v"], a["f"], a["angle"], a["rate"], z)


def confirm_parent(branch, prior, observed, trace):
    n = branch.start
    keys = [f["proof"] for f in observed["frames"][: n + 1]]
    if keys != [f["proof"] for f in prior["frames"][: n + 1]] or (
        n and prior["trace"] != ck.hash_arrays(trace[: n * branch.source.count + 1])
    ):
        raise ValueError("Unexpected parent trajectory")


def replay(db, raw, book):
    cfg, parent, meta, jobs = exp.conditions()
    source = starting_point(db, cfg, parent, jobs[0], book, raw)
    records = {}
    overlap = {}
    commands = []
    f = t = 0
    runs_table = pa.Table.from_batches(list(db.batches("runs", "train")))
    runs = runs_table.to_pylist()
    if not run_table(runs).equals(runs_table):
        raise ValueError("Unexpected schema for unheated drive runs")
    for b, row in zip(jobs, runs, strict=True):
        item = raw["records"][b.name]
        if row != metadata(cfg, b, item, raw["origin"], f, t):
            raise ValueError("Different step counts, offsets or methods")
        system, state, key = reader.setup(cfg, b.source, source, {})
        initial = (system, state, key, source["info"]["build"])
        z = data.read_trace(db, b.name)
        trace = np.column_stack([z[col] for col in launch.COLUMNS])
        stream = reader.blocks(db, label(b), row, trace)
        first = [next(stream) for _ in range(3)]
        ids = list(initial_motion(first))
        if ids != overlap.setdefault(b.source.name, ids):
            raise ValueError("Branches differ before the first command")
        rec = study.walk(cfg, parent, meta, b, initial, chain(first, stream), None)
        confirm_parent(b, book["runs"][b.source.name], rec, trace)
        records[b.name] = rec
        commands.extend(intervals(b, rec))
        f += row["frames"]
        t += row["samples"]
        print(b.name, f, t, flush=True)
    rebuilt = dict(origin=source["key"], host=source["info"]["build"], plan=meta, records=records)
    study.checks(raw, rebuilt)
    if len(overlap) != 4 or not audit.close(
        study.summarize(raw)["comparison"], study.summarize(rebuilt)["comparison"]
    ):
        raise ValueError("Different paired comparisons")
    measured = [v for batch in db.batches("intervals", "train") for v in batch.to_pylist()]
    if not audit.close(commands, measured):
        raise ValueError("Different interval labels")


def totals(counts):
    if counts != {k: dict(train=v) for k, v in EXPECTED.items()}:
        raise ValueError("Incomplete pitch release")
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
    raw, book = verified_inputs()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "snapshot")
        tables(pkg, raw, book)
        info = totals(pkg.totals)
        for path in SOURCES:
            pkg.add(path, provenance(path))
        pkg.finish(
            CARD,
            "AtomPile Bevel Pitch",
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
            raise ValueError("Different pitch source " + p.name)
    for name, table in zip(("sites", "bonds"), data.reference(), strict=True):
        if not pa.Table.from_batches(list(db.batches(name, "train"))).equals(table):
            raise ValueError("Changed drawing")
    replay(db, *verified_inputs())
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
