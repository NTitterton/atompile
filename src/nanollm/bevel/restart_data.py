"""Read the energies, charges and forces along a switched-potential trajectory."""

from __future__ import annotations

from itertools import repeat

import numpy as np
import pyarrow as pa

from . import launch_data as data
from .restart import Field

LABELS = {"airebo": "AIREBO", "ensemble": "AIMNet2-wB97M-D3-mean"}
MEMBERS = pa.schema(
    dict(
        run=pa.string(),
        step=pa.int32(),
        member=pa.int8(),
        energy_ev=pa.float64(),
        charge_e=pa.list_(pa.float32()),
        forces_ev_a=pa.list_(pa.float32()),
        frame_sha256=pa.string(),
    )
)
STARTS = pa.schema(
    dict(
        run=pa.string(),
        origin=data.VEC,
        x=data.VEC,
        v=data.VEC,
        f=data.VEC,
        reference=data.VEC,
        sha256=pa.string(),
    )
)


def members(db, meta):
    """Require consecutive groups of four, in the same frame order as the trajectory."""
    n = meta["frames"]
    if meta["member_start"] is None or meta["member_rows"] != 4 * n:
        raise ValueError("Missing predictions")
    offset = 0
    bucket = []
    for batch in db.batches(
        "members", "train", offset=meta["member_start"], take=4 * n, batch_size=8
    ):
        if not batch.schema.equals(MEMBERS) or any(c.null_count for c in batch.columns):
            raise ValueError("Unexpected neural field layout")
        for i in range(len(batch)):
            r = data.row(batch, i)
            if (r["run"], r["step"], r["member"]) != (meta["run"], offset // 4, offset % 4):
                raise ValueError("Different member ordering")
            force = data.vector(batch, "forces_ev_a", i)
            charge = data.vector(batch, "charge_e", i, cols=1).ravel()
            if charge.shape != (data.N,):
                raise ValueError("Missing site charges")
            bucket.append((r["energy_ev"], force, charge, r["frame_sha256"]))
            offset += 1
            if len(bucket) == 4:
                energy, forces, charges, keys = zip(*bucket, strict=True)
                if len(set(keys)) != 1:
                    raise ValueError("Predictions on different coordinates")
                yield (
                    keys[0],
                    Field.learned(np.asarray(energy), np.stack(forces), np.stack(charges)),
                )
                bucket = []
    if offset != 4 * n or bucket:
        raise ValueError("Missing members")


def paired(db, run):
    """Return the integrated frame and the individual force fields used in the step."""
    from .launch_checks import hash_arrays

    meta = data.find(db, run)
    method = meta["method"]
    if meta["force_model"] != LABELS.get(method) or method not in LABELS:
        raise ValueError("Different force model")
    if method == "airebo" and (meta["member_start"] is not None or meta["member_rows"] != 0):
        raise ValueError("Unexpected classical members")
    extra = members(db, meta) if method == "ensemble" else repeat(None, meta["frames"])
    for frame, raw in zip(data.read_frames(db, run), extra, strict=True):
        if raw is None:
            yield frame, Field.classical(frame.energy_ev, frame.forces)
            continue
        key, field = raw
        energy, force = field.average()
        if (
            key != hash_arrays(frame.positions, frame.velocities, frame.forces)
            or energy != frame.energy_ev
            or not np.array_equal(force, frame.forces)
        ):
            raise ValueError("Neural members do not recover the integrated frame")
        yield frame, field
