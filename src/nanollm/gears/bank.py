"""Publish the simulation fields and reconstruct the scoring tables from portable Parquet."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest

from .load import follow
from .parts import OBSERVABLES, Mesh
from .surface import AXIAL, CLOCKS, DEVIATION, ROOT, Grid

GEARS = {
    "train": ("P6-P6", "B8-B8", "S8-S8", "S8-S16", "S16-S16"),
    "validation": ("B8-S16", "B8-S8"),
    "test": ("S8-H16", "H16-S16", "S16-S32"),
}
LOADS = (160, 240, 360, 540, 810, 1215, 1820, 2730, 4095)
SIGNED = tuple(-x for x in LOADS) + LOADS
METRICS = (
    "equilibrium_fraction",
    "min_r_over_sigma",
    "max_reaction_nn",
    "edge_margin_ev",
    "max_error_teeth",
    "phase_std_teeth",
    "max_step_teeth",
    "torque_rms_ratio",
    "peak_input_pn_nm",
    "positive_work_ratio",
)
BASE = dict(
    split=pa.string(),
    mesh=pa.string(),
    clock=pa.int16(),
    span_id=pa.int16(),
    axial_id=pa.int16(),
    span_angstrom=pa.float64(),
    axial_angstrom=pa.float64(),
)
FIELDS = pa.schema(
    {
        **BASE,
        "driver": pa.string(),
        "follower": pa.string(),
        "driver_teeth": pa.int16(),
        "follower_teeth": pa.int16(),
        "turn_teeth": pa.list_(pa.float64()),
        "error_teeth": pa.list_(pa.float64()),
        **{k: pa.list_(pa.float32()) for k in OBSERVABLES},
    },
    metadata={b"order": b"turn-major,error-minor"},
)
SCORES = pa.schema({**BASE, "load_pn_nm": pa.int32(), **dict.fromkeys(METRICS, pa.float64())})


def split_for(mesh):
    (split,) = [s for s, pairs in GEARS.items() if mesh in pairs]
    return split


def export(grid: Grid, dest: Path, *, root=ROOT, report=Path(".local/gear-reports")):
    split = split_for(grid.mesh.key)
    key = grid.key
    recipe = hashlib.sha256()
    for name in ("surface.py", "bank.py", "load.py", "contact.c", "parts.py"):
        recipe.update(Path(__file__).with_name(name).read_bytes())
    recipe.update(grid.folder(root).name.encode())
    monitor = report / f"{key}.json"
    field = dest / "fields" / split / f"{key}.parquet"
    labels = dest / "loads" / split / f"{key}.parquet"
    if monitor.exists() and field.exists() and labels.exists():
        done = json.loads(monitor.read_bytes())
        if (
            done["recipe"] == recipe.hexdigest()
            and done["load_sha256"] == digest(labels)
            and done["field_sha256"] == digest(field)
        ):
            return done
    for item in (field, labels):
        item.parent.mkdir(parents=True, exist_ok=True)
    q = field.with_suffix(".tmp")
    p = labels.with_suffix(".tmp")
    rows = 0
    with (
        pq.ParquetWriter(
            q, FIELDS, compression="zstd", compression_level=2, use_dictionary=False
        ) as sink,
        pq.ParquetWriter(p, SCORES, compression="zstd") as scorer,
    ):
        for i, data in enumerate(grid.data(root)):
            base = [
                dict(
                    split=split,
                    mesh=grid.mesh.key,
                    clock=grid.clock,
                    span_id=i,
                    axial_id=j,
                    span_angstrom=grid.span[i],
                    axial_angstrom=h,
                )
                for j, h in enumerate(AXIAL)
            ]
            body = []
            for j, row in enumerate(base):
                body.append(
                    dict(
                        **row,
                        driver=grid.mesh.driver.origin,
                        follower=grid.mesh.follower.origin,
                        driver_teeth=grid.mesh.driver.teeth,
                        follower_teeth=grid.mesh.follower.teeth,
                        turn_teeth=grid.turn,
                        error_teeth=DEVIATION,
                        **{
                            k: np.ascontiguousarray(data[j, ..., index].ravel())
                            for index, k in enumerate(OBSERVABLES)
                        },
                    )
                )
            sink.write_table(pa.Table.from_pylist(body, schema=FIELDS))
            group = []
            for load in SIGNED:
                metrics = follow(grid, data, load).metrics()
                if tuple(metrics) != METRICS or not np.isfinite(list(metrics.values())).all():
                    raise ValueError(f"Invalid loaded response in {key}")
                for j, row in enumerate(base):
                    group.append(
                        dict(**row, load_pn_nm=load, **{k: v[j] for k, v in metrics.items()})
                    )
            scorer.write_table(pa.Table.from_pylist(group, schema=SCORES))
            rows += len(group)
    if (
        pq.ParquetFile(q).metadata.num_rows * len(SIGNED) != rows
        or pq.ParquetFile(p).metadata.num_rows != rows
    ):
        raise ValueError("Missing gear simulations")
    done = dict(
        key=key,
        split=split,
        recipe=recipe.hexdigest(),
        configurations=rows // len(SIGNED),
        placements=int(rows // len(SIGNED) * len(grid.turn) * len(DEVIATION)),
        loads=rows,
        bytes=q.stat().st_size + p.stat().st_size,
        field_sha256=digest(q),
        load_sha256=digest(p),
    )
    p.replace(labels)
    q.replace(field)
    atomic_json(monitor, done)
    return done


def load_mesh(dest, mesh, clocks=CLOCKS):
    """Read back and check all geometry indices, independently of row order."""
    split = split_for(mesh)
    tables = []
    for clock in clocks:
        table = pq.read_table(dest / "loads" / split / f"{mesh}-k{clock}.parquet")
        if not table.schema.equals(SCORES):
            raise ValueError("Invalid gear Parquet schema")
        n = len(table)
        data = table.to_pydict()
        count = len(AXIAL) * len(SIGNED)
        if (
            n % count
            or set(data["clock"]) != {clock}
            or set(data["mesh"]) != {mesh}
            or set(data["split"]) != {split}
        ):
            raise ValueError("Crossed gear groups or wrong dimensions")
        dims = (n // count, len(AXIAL), len(SIGNED))
        index = (data["span_id"], data["axial_id"], [SIGNED.index(t) for t in data["load_pn_nm"]])
        if len(np.unique(np.ravel_multi_index(index, dims))) != n:
            raise ValueError("Incomplete score matrix")
        values = np.empty(dims + (len(METRICS),))
        values[index] = np.stack([data[k] for k in METRICS], axis=-1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite scores")
        tables.append(values)
    return np.stack(tables)


def ready(pair, clock, root=ROOT):
    grid = Grid(Mesh.parse(pair), clock)
    folder = grid.folder(root)
    return all((folder / f"{i:02d}.npy").is_file() for i in range(len(grid.span)))
