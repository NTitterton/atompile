"""Export native force, motion and angular feedback data for flexible bevel launches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import bevel_launch as experiment
import launch_audit as audit
import launch_results as results
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from nanollm.bevel import geometry, launch
from nanollm.bevel import launch_checks as checks
from nanollm.bevel import launch_data as data

CARD = Path("cards/bevel-launch.md")
DEST = Path("artifacts/experiments/bevel-launch")
RECEIPT = Path("reports/bevel-launch-dataset.json")
SOURCES = (
    Path("sources/catalog.json"),
    Path("sources/objects.csv"),
    Path("third_party/Diamond_Machine_Parts.LICENSE"),
    Path("reports/bevel-checks.json"),
    experiment.PLAN,
    experiment.FLEX,
    experiment.SELECTION,
    experiment.control.PLAN,
    audit.ARCHIVE,
    audit.REPLAY,
    results.REPORT,
    results.TABLE,
)


def provenance(path):
    if path == experiment.PLAN:
        return "provenance/plan.json"
    if path == results.REPORT:
        return "provenance/outcomes.json"
    return "provenance/" + path.name


def store(pkg, name, table, part=0):
    file = pkg.path.parent / f"{name}-{part:04d}.parquet"
    group = {"frames": 2, "relaxations": 1, "steps": 8192}.get(name, 2048)
    pq.write_table(
        table,
        file,
        compression="zstd",
        row_group_size=group,
        use_dictionary=["run"] if "run" in table.column_names else False,
    )
    if not pq.ParquetFile(file).read().equals(table):
        raise ValueError("Changed values after Parquet encoding")
    pkg.table(name, "train", file, rows=len(table))
    file.unlink()


def frame(job, k, info, t, arrays, raw):
    keys = ("x", "v", "f")
    return dict(
        run=job.name,
        block=k,
        step=info["state"]["step"],
        time_ps=float(t),
        stage="heat" if job.heat else "drive",
        assembly=job.assembly,
        program=None if job.heat else job.program,
        start=job.preparation,
        load_pn_nm=job.load,
        energy_ev=info["state"]["potential"],
        positions_angstrom=arrays["x"].ravel(),
        velocities_angstrom_ps=arrays["v"].ravel(),
        forces_ev_a=arrays["f"].ravel(),
        sha256=checks.hash_arrays(*(arrays[k] for k in keys)),
        evidence=json.dumps(dict(info=info, data=raw), separators=(",", ":"), allow_nan=False),
    )


def metadata(cfg, j, record, frames, samples):
    s = next(s for s in cfg["setups"] if s["name"] == j.preparation)
    m = next((p for p in cfg["programs"] if p["id"] == j.program), None)
    q = cfg["duty"]
    u = cfg["shared"]
    a = cfg["assemblies"][j.assembly]
    return dict(
        run=j.name,
        stage="heat" if j.heat else "drive",
        assembly=j.assembly,
        program=None if j.heat else j.program,
        start=j.preparation,
        seed=j.seed,
        driver_offset_angstrom=a["drive"],
        output_offset_angstrom=a["output"],
        drive_tube_turns=u["drive_tube_turns"],
        output_tube_turns=u["output_tube_turns"],
        pitch_ps=None if j.heat else q["pitch_ps"],
        load_pn_nm=j.load,
        bias=None if j.heat else u["bias"],
        gain=m["gain"] if m else None,
        limit=None if j.heat else u["limit"],
        interval_ps=None if j.heat else u["interval_ps"],
        step_fs=s["step_fs"],
        frame_start=frames,
        frames=j.blocks + 1,
        sample_start=samples,
        samples=1 + j.blocks * j.count,
        steps_per_block=j.count,
        trace_sha256=record["trace"],
        parent_sha256=record["source"],
    )


def relaxation(a, record, arrays):
    m = record["info"]["minimization"]
    return dict(
        assembly=a,
        energy_ev=m["energy_ev"],
        final_energy_ev=m["final_ev"],
        **{k: v.ravel() for k, v in arrays.items()},
        sha256=record["arrays"],
    )


def trace_table(name, trace):
    n = len(trace)
    return pa.Table.from_pydict(
        dict(
            run=[name] * n,
            step=np.arange(n, dtype=np.int32),
            **dict(zip(launch.COLUMNS, trace.T, strict=True)),
        ),
        schema=data.TRACE,
    )


def tables(pkg, cfg, book, root):
    sites, edges = data.reference()
    store(pkg, "sites", sites)
    store(pkg, "bonds", edges)
    relaxed = []
    for a in cfg["assemblies"]:
        record = book["starts"][a]
        info, key, arrays = experiment.get(experiment.seed_path(root, a))
        if info != record["info"] or key != record["proof"]:
            raise ValueError("Changed relaxed mounting")
        relaxed.append(relaxation(a, record, arrays))
    store(pkg, "relaxations", pa.Table.from_pylist(relaxed, schema=data.RELAXED))
    frames = samples = 0
    rows = []
    for i, j in enumerate(experiment.schedule(cfg)):
        saved = book["runs"][j.name]
        chunk = []
        numbers = []
        for k, (info, key, arrays) in enumerate(audit.directory_blocks(root, j)):
            t = arrays["trace"]
            if key != saved["frames"][k]["proof"]:
                raise ValueError("Changed motion block")
            raw = experiment.read(experiment.block_path(root, j, k))["data"]
            chunk.append(frame(j, k, info, t[-1, 0], arrays, raw))
            numbers.append(t)
        trace = np.concatenate(numbers)
        if checks.hash_arrays(trace) != saved["trace"]:
            raise ValueError("Changed scalar history")
        store(pkg, "frames", pa.Table.from_pylist(chunk, schema=data.CHECKPOINT), i)
        store(pkg, "steps", trace_table(j.name, trace), i)
        rows.append(metadata(cfg, j, saved, frames, samples))
        frames += len(chunk)
        samples += len(trace)
        print(j.name, frames, samples, flush=True)
    store(pkg, "runs", pa.Table.from_pylist(rows))
    return dict(
        frames=frames, force_vectors=frames * data.N, samples=samples, trajectories=len(rows)
    )


def build(dest):
    cfg = experiment.settings()
    report = experiment.read(results.REPORT)
    replay = experiment.read(audit.REPLAY)
    if (
        report["archive"] != digest(audit.ARCHIVE)
        or replay["archive"] != report["archive"]
        or report["table"] != digest(results.TABLE)
        or replay["states"] != 1516
        or max(replay["energy_ev"], replay["force_ev_a"]) > 2e-6
    ):
        raise ValueError("Finish the force and energy audit first")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new folder")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "snapshot")
        info = tables(pkg, cfg, audit.read(), experiment.ROOT)
        if (info["frames"], info["samples"], info["trajectories"]) != (1510, 2280046, 46):
            raise ValueError("Incomplete heat or drive runs")
        for path in SOURCES:
            pkg.add(path, provenance(path))
        pkg.finish(
            CARD,
            "AtomPile Bevel Launch",
            "runs",
            dict(SOURCE=geometry.RAW, VECTORS=f"{info['force_vectors']:,}"),
        )
        result = verify(pkg.path, sha256=digest(pkg.path / "manifest.json"))
        result.update(
            counts=dict(pkg.totals),
            **info,
            archive=digest(audit.ARCHIVE),
            command=digest(Path(__file__)),
            reader=digest(Path(data.__file__)),
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Choose a new folder")
        pkg.path.rename(dest)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DEST)
    p.add_argument("--out", type=Path, default=RECEIPT)
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        p.error("Choose a new receipt")
    obj = build(a.dest)
    atomic_json(a.out, obj)
    print(obj["sha256"], obj["counts"], obj["force_vectors"])
