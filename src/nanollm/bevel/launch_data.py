"""Stream a single flexible transmission record and its native force vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from . import data, elastic, geometry, launch, launch_checks

N = 10092
VEC = pa.list_(pa.float64())
CHECKPOINT = pa.schema(
    [
        ("run", pa.string()),
        ("block", pa.int32()),
        ("step", pa.int32()),
        ("time_ps", pa.float64()),
        ("stage", pa.string()),
        ("assembly", pa.string()),
        ("program", pa.int32()),
        ("start", pa.string()),
        ("load_pn_nm", pa.float64()),
        ("energy_ev", pa.float64()),
        ("positions_angstrom", VEC),
        ("velocities_angstrom_ps", VEC),
        ("forces_ev_a", VEC),
        ("sha256", pa.string()),
        ("evidence", pa.string()),
    ]
)
TRACE = pa.schema(
    [("run", pa.string()), ("step", pa.int32()), *((k, pa.float64()) for k in launch.COLUMNS)]
)
RELAXED = pa.schema(
    [
        ("assembly", pa.string()),
        ("energy_ev", pa.float64()),
        ("final_energy_ev", pa.float64()),
        ("start", VEC),
        ("force", VEC),
        ("relaxed", VEC),
        ("final_force", VEC),
        ("history", VEC),
        ("sha256", pa.string()),
    ]
)


def reference():
    b = geometry.assembly()
    sites, bonds = data.pieces()
    fixed = elastic.restraints("anchors")
    labels = np.full(N, "free", dtype=object)
    labels[fixed & (b.chunks < 2)] = "fixed"
    labels[fixed & (b.chunks == 2)] = "motor"
    labels[fixed & (b.chunks == 3)] = "load"
    rim = np.zeros(N, dtype=bool)
    for p in (b.drive, b.output):
        r = np.linalg.norm(p.gear[:, 3:6], axis=1)
        rim[p.gear_ids[r >= np.quantile(r, 0.90)]] = True
    return sites.append_column("actuation", pa.array(labels)).append_column(
        "rim", pa.array(rim)
    ), bonds


def row(batch, i):
    return {
        k: batch[k][i].as_py() for k in batch.schema.names if not pa.types.is_list(batch[k].type)
    }


def vector(batch, k, i, cols=3):
    a = batch[k][i]
    if not a.is_valid or a.values.null_count or not len(a.values):
        raise ValueError("Missing numerical vector")
    x = a.values.to_numpy(zero_copy_only=True).reshape(-1, cols)
    if not np.isfinite(x).all() or cols == 3 and x.shape != (N, 3):
        raise ValueError("Expected finite ordered arrays")
    return x


@dataclass(frozen=True)
class Frame:
    run: str
    step: int
    time_ps: float
    energy_ev: float
    positions: np.ndarray
    velocities: np.ndarray
    forces: np.ndarray

    @classmethod
    def read(cls, batch, i):
        r = row(batch, i)
        vectors = [
            vector(batch, k, i)
            for k in ("positions_angstrom", "velocities_angstrom_ps", "forces_ev_a")
        ]
        if (
            r["sha256"] != launch_checks.hash_arrays(*vectors)
            or not np.isfinite([r["time_ps"], r["energy_ev"]]).all()
        ):
            raise ValueError("Changed frame")
        return cls(r["run"], r["step"], r["time_ps"], r["energy_ev"], *vectors)


def frames(db, *, offset=0, take=None):
    """Keep coordinates, velocities and all site forces in the original order."""
    for batch in db.batches("frames", "train", offset=offset, take=take, batch_size=4):
        if not batch.schema.equals(CHECKPOINT):
            raise ValueError("Unexpected frame layout")
        for i in range(len(batch)):
            yield Frame.read(batch, i)


def find(db, name):
    jobs = [
        r for batch in db.batches("runs", "train") for r in batch.to_pylist() if r["run"] == name
    ]
    if len(jobs) != 1:
        raise ValueError("Unknown or repeated trajectory")
    return jobs[0]


def read_frames(db, name):
    meta = find(db, name)
    n = 0
    for frame in frames(db, offset=meta["frame_start"], take=meta["frames"]):
        if frame.run != name or frame.step != n * meta["steps_per_block"]:
            raise ValueError("Changed frame order")
        yield frame
        n += 1
    if n != meta["frames"]:
        raise ValueError("Truncated trajectory")


def read_trace(db, name):
    """Read the endpoints and all intervening scalar samples for one run."""
    meta = find(db, name)
    parts = []
    first = 0
    for batch in db.batches(
        "steps", "train", offset=meta["sample_start"], take=meta["samples"], batch_size=65536
    ):
        if (
            not batch.schema.equals(TRACE)
            or any(c.null_count for c in batch.columns)
            or not np.array_equal(batch["step"].to_numpy(), np.arange(first, first + len(batch)))
            or any(k != name for k in set(batch["run"].dictionary_encode().dictionary.to_pylist()))
        ):
            raise ValueError("Nonconsecutive steps")
        parts.append(np.column_stack([batch[k].to_numpy() for k in launch.COLUMNS]))
        first += len(batch)
    if first != meta["samples"]:
        raise ValueError("Missing scalar trace")
    z = np.concatenate(parts)
    if launch_checks.hash_arrays(z) != meta["trace_sha256"]:
        raise ValueError("Different scalar data")
    return {k: a for k, a in zip(launch.COLUMNS, z.T, strict=True)}
