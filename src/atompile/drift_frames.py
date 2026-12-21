"""Atomic snapshots from exact repeats of the four first-seed sleeve trajectories."""

from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm import dynamics, geometry, shaft_drift
from nanollm import spin_transfer as spin

from . import spindown
from .fetch import atomic_json, digest

ROOT = Path("artifacts/atompile/drift-frames")
PARENT = Path("artifacts/atompile/drift")
SOURCE = Path("runs/shaft-frames")
ARMS = shaft_drift.ARMS
GRAPH = "bearing_drift_parts"
FRAMES = "bearing_drift_frames"
N = 641
STEP = 400
HEADER = "ITEM: ATOMS id type x y z vx vy vz fx fy fz"
KEYS = dict(arm=pa.string(), bearing=pa.string(), seed=pa.int32(), result_sha256=pa.string())
GRAPH_SCHEMA = pa.schema(
    dict(
        **KEYS,
        shaft_count=pa.int32(),
        atomic_numbers=pa.list_(pa.int8()),
        fixed_indices=pa.list_(pa.int32()),
        bond_index=pa.list_(pa.list_(pa.int32())),
    )
)
VECTORS = ("positions_angstrom", "velocities_angstrom_ps", "applied_forces_ev_angstrom")
FRAME_SCHEMA = pa.schema(
    dict(
        **KEYS,
        step=pa.int32(),
        time_ps=pa.float64(),
        **dict.fromkeys(VECTORS, pa.list_(pa.list_(pa.float64()))),
    )
)


def graph(r):
    b = geometry.Bearing.parse(r["bearing"])
    a, z = b.parts()
    edges = np.vstack([geometry.bonds(a), geometry.bonds(z) + len(a)])
    return dict(
        arm=r["policies"][0],
        bearing=r["bearing"],
        seed=r["seed"],
        result_sha256=r["result_sha256"],
        shaft_count=len(a),
        atomic_numbers=np.r_[a.numbers, z.numbers].tolist(),
        bond_index=edges.tolist(),
        fixed_indices=dynamics.clamps(b).tolist(),
    )


def read_dump(path, reference, *, count=N):
    """Require explicit sorted atom IDs, nonperiodic boundaries and the original types."""
    types = np.where(np.array(reference["atomic_numbers"]) == 6, 1, 2)
    rows = len(types)
    out = np.empty((count, rows, 3, 3))
    with path.open("rt", encoding="ascii") as handle:
        for index in range(count):
            lines = [handle.readline().strip() for _ in range(9)]
            if (
                lines[:5]
                != [
                    "ITEM: TIMESTEP",
                    str(index * STEP),
                    "ITEM: NUMBER OF ATOMS",
                    str(rows),
                    "ITEM: BOX BOUNDS ff ff ff",
                ]
                or lines[8] != HEADER
            ):
                raise ValueError("Changed atomic trajectory header")
            raw = np.loadtxt(handle, max_rows=rows, ndmin=2)
            if (
                raw.shape != (rows, 11)
                or not np.isfinite(raw).all()
                or not np.array_equal(raw[:, 0], np.arange(1, rows + 1))
                or not np.array_equal(raw[:, 1], types)
            ):
                raise ValueError("Unsorted or changed atoms")
            out[index] = raw[:, 2:].reshape(rows, 3, 3)
        if handle.read().strip():
            raise ValueError("Extra frames")
    return out


def compare(guide, r, d):
    """Recover center, moment of inertia and z angular momentum directly from all sampled atoms."""
    n = guide["shaft_count"]
    z = np.asarray(guide["atomic_numbers"])
    pin = guide["fixed_indices"]
    if d.shape != (N, len(z), 3, 3) or not np.isfinite(d).all() or not np.isin(z, [1, 6]).all():
        raise ValueError("Wrong atomic measurements")
    if np.any(d[:, pin, 1:] != 0.0) or np.any(d[:, pin, 0] != d[0, pin, 0]):
        raise ValueError("Moved or accelerated clamp")
    x, v = d[:, :n, 0], d[:, :n, 1]
    m = np.where(z[:n] == 6, 12.011, 1.008)
    c = np.average(x, axis=1, weights=m)
    rel = x - c[:, None, :]
    inertia = (rel[:, :, :2] ** 2).sum(2) @ m
    angular = (rel[:, :, 0] * v[:, :, 1] - rel[:, :, 1] * v[:, :, 0]) @ m
    k = STEP // dynamics.STRIDE
    for name, got, eps in (
        ("shaft_center_angstrom", c, 1e-11),
        ("izz_amu_a2", inertia, 1e-7),
        ("lz_amu_a2_per_ps", angular, 1e-7),
    ):
        expected = np.asarray(r[name])[::k]
        if got.shape != expected.shape or not np.allclose(expected, got, rtol=0, atol=eps):
            raise ValueError(f"Different {name}")
    if not np.array_equal(d[-1, :, 0], r["final_xyz_angstrom"]):
        raise ValueError("End coordinates differ from original published trajectory")
    return dict(
        center_error_angstrom=float(
            np.max(np.abs(c - np.asarray(r["shaft_center_angstrom"])[::k]))
        ),
        lz_error=float(np.max(np.abs(angular - np.asarray(r["lz_amu_a2_per_ps"])[::k]))),
        inertia_error=float(np.max(np.abs(inertia - np.asarray(r["izz_amu_a2"])[::k]))),
    )


def nested(a):
    """Store the three components explicitly, without converting millions of scalars in Python."""
    values = pa.array(np.ascontiguousarray(a).reshape(-1))
    return pa.ListArray.from_arrays(
        np.arange(len(a) + 1, dtype=np.int32) * a.shape[1],
        pa.ListArray.from_arrays(np.arange(len(values) // 3 + 1, dtype=np.int32) * 3, values),
    )


def arrays(table):
    cols = []
    for k in VECTORS:
        col = table[k].combine_chunks()
        vectors = col.values
        sites = col.value_lengths().to_numpy()
        if (
            not len(sites)
            or np.any(sites != sites[0])
            or np.any(vectors.value_lengths().to_numpy() != 3)
            or col.null_count
            or vectors.null_count
            or vectors.values.null_count
        ):
            raise ValueError("Invalid atom vector layout")
        cols.append(vectors.values.to_numpy().reshape(len(sites), sites[0], 3))
    return np.stack(cols, axis=2)


def block(ref, data):
    n = len(data)
    steps = np.arange(n) * STEP
    return pa.Table.from_pydict(
        dict(
            **{k: [ref[k]] * n for k in KEYS},
            step=steps,
            time_ps=steps * dynamics.DT_PS,
            **{key: nested(data[:, :, j]) for j, key in enumerate(VECTORS)},
        ),
        schema=FRAME_SCHEMA,
    )


def inspect_frame_table(path, guide):
    source = pq.ParquetFile(path)
    if source.metadata.num_rows != N or not source.schema_arrow.equals(FRAME_SCHEMA):
        raise ValueError("Changed frame table")
    table = source.read()
    steps = np.arange(N) * STEP
    if (
        any(table[k].to_pylist() != [guide[k]] * N for k in KEYS)
        or not np.array_equal(table["step"].to_numpy(), steps)
        or not np.array_equal(table["time_ps"].to_numpy(), steps * dynamics.DT_PS)
    ):
        raise ValueError("Unmatched trajectory or times")
    return arrays(table)


def group(parent):
    spindown.validate(parent, followup=True)
    seed = spin.read(parent / "plan.json")["settings"]["seeds"][0]
    examples = pq.ParquetFile(parent / "runs.parquet").read().to_pylist()
    rows = {r["policies"][0]: r for r in examples if r["seed"] == seed}
    if set(rows) != set(ARMS):
        raise ValueError("Need one trajectory per arm")
    return rows


def check(folder=ROOT, parent=PARENT):
    info = spin.read(folder / "manifest.json")
    refs = group(parent)
    if (
        info["parent"] != digest(parent / "runs.parquet")
        or set(info["sources"]) != set(ARMS)
        or info["stride"] != STEP
        or info["frames"] != N * len(ARMS)
        or info["sites"] != N * sum(len(row["final_xyz_angstrom"]) for row in refs.values())
    ):
        raise ValueError("Different source trajectories")
    path = folder / "parts.parquet"
    table = pq.ParquetFile(path)
    if (
        digest(path) != info["graphs"]
        or not table.schema_arrow.equals(GRAPH_SCHEMA)
        or table.read().to_pylist() != [graph(refs[k]) for k in ARMS]
    ):
        raise ValueError("Different atom graphs")
    for arm in ARMS:
        r = refs[arm]
        detail = info["sources"][arm]
        guide = graph(r)
        path = folder / (arm + ".parquet")
        proof = spin.read(folder / (arm + ".json"))
        if (
            digest(path) != detail["frames"]
            or digest(folder / (arm + ".json")) != detail["record"]
            or proof["parent"] != r["result_sha256"]
            or proof["stride"] != STEP
            or proof["steps"] != (N - 1) * STEP
            or proof["readings"] != len(r["time_ps"])
            or proof["atoms"] != len(guide["atomic_numbers"])
            or proof["seed"] != r["seed"]
            or proof["bearing"] != r["bearing"]
            or proof["arm"] != arm
            or proof["binary"] != spin.read(parent / "report.json")["binary"]
        ):
            raise ValueError("Unmatched dump lineage")
        errors = compare(guide, r, inspect_frame_table(path, guide))
        if any(
            not math.isclose(value, detail["max_errors"][k], abs_tol=1e-8)
            for k, value in errors.items()
        ):
            raise ValueError("Different atomic replay")
    return info


def build(source=SOURCE, parent=PARENT, dest=ROOT):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    refs = group(parent)
    guides = [graph(refs[a]) for a in ARMS]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "frames"
        folder.mkdir()
        pq.write_table(
            pa.Table.from_pylist(guides, schema=GRAPH_SCHEMA),
            folder / "parts.parquet",
            compression="zstd",
        )
        sources = {}
        for guide in guides:
            k = guide["arm"]
            path = source / (k + ".dump")
            if digest(path) != spin.read(source / (k + ".json"))["dump"]:
                raise ValueError("Changed LAMMPS dump")
            d = read_dump(path, guide)
            errors = compare(guide, refs[k], d)
            out = folder / (k + ".parquet")
            pq.write_table(
                block(guide, d), out, compression="zstd", row_group_size=64, use_dictionary=False
            )
            doc = folder / (k + ".json")
            shutil.copyfile(source / doc.name, doc)
            sources[k] = dict(frames=digest(out), record=digest(doc), max_errors=errors)
        meta = dict(
            sources=sources,
            frames=N * len(guides),
            stride=STEP,
            parent=digest(parent / "runs.parquet"),
            graphs=digest(folder / "parts.parquet"),
            sites=N * sum(len(r["atomic_numbers"]) for r in guides),
        )
        atomic_json(folder / "manifest.json", meta)
        check(folder, parent)
        folder.rename(dest)
    return meta


def add_release(pkg, folder, parent):
    info = check(folder, parent)
    pkg.table(GRAPH, "reference", folder / "parts.parquet", rows=4, sha256=info["graphs"])
    for k, item in info["sources"].items():
        pkg.table(FRAMES, "diagnostic", folder / (k + ".parquet"), rows=N, sha256=item["frames"])
        pkg.add(folder / (k + ".json"), f"provenance/drift-frames/{k}.json", sha256=item["record"])
    pkg.add(folder / "manifest.json", "provenance/drift-frames/manifest.json")
