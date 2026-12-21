"""Portable estimates of work, clearance and failure, made without direct outcomes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import contact_fields as cf
from . import coordinate_inputs as encoding
from . import fast_turn as ft
from . import turn_arrays as ta

LOADS = (-810, -360, 360, 810)
NOMINAL = (18, 54)
SETTINGS = ("nominal_18", "nominal_54", "near", "far", "reverse")
SHAPE = (len(cf.PAIRS), 23, 11, 3, len(LOADS), len(SETTINGS))
KEYS = ("mesh", "span_angstrom", "axial_angstrom", "clock", "nominal_load_pn_nm", "setting")
VALUES = ft.OUTPUTS[2:10]
MEASURES = (
    *ft.STATES,
    "completion",
    "initial_phase",
    "peak_phase",
    "ratio_error",
    "peak_reaction",
    "support_use",
    "gap",
    "work_error",
    "delivery",
    "passed",
    "credited",
)
SCHEMA = pa.schema(
    {
        "mesh": pa.string(),
        "span_angstrom": pa.float64(),
        "axial_angstrom": pa.float64(),
        "clock": pa.int16(),
        "nominal_load_pn_nm": pa.int16(),
        "setting": pa.string(),
        "status": pa.string(),
        **dict.fromkeys(VALUES, pa.float64()),
    },
    metadata={
        b"kind": b"atompile-fast-turns-1",
        b"warning": b"Approximation from static contact fields. Exclude from direct test labels.",
        b"positions": b"Before applying mounting offsets",
        b"steps_per_pitch": str(ft.TICKS).encode(),
        b"settings": json.dumps(SETTINGS).encode(),
    },
)


def addresses():
    for mesh in cf.PAIRS:
        for span in cf.spans(mesh)[1:-1]:
            for axial in cf.AXIAL[1:-1]:
                for clock in cf.CLOCKS:
                    for load in LOADS:
                        for setting in SETTINGS:
                            yield mesh, float(span), float(axial), clock, load, setting


def indices(requests):
    pos = np.stack([cf.index(q) for q in requests])
    i, x, y, k = np.unravel_index(pos, cf.SHAPE)
    if not ((x >= 1) & (x <= 23) & (y >= 1) & (y <= 11)).all():
        raise ValueError("Only interior mountings have a complete stress menu")
    force = np.asarray([LOADS.index(q.load) for q in requests])
    nominal = np.asarray([NOMINAL.index(q.pitch) for q in requests])
    options = np.column_stack((nominal, np.tile([2, 3, 4], (len(requests), 1))))
    return np.ravel_multi_index(
        (
            i[..., None],
            (x - 1)[..., None],
            (y - 1)[..., None],
            k[..., None],
            force[:, None, None],
            options[:, None, :],
        ),
        SHAPE,
    )


def passed(records, limits):
    """Estimate the four binary grades. Apply each request's own support limit."""
    status, _, _, phase, ratio, peak, gap, error, delivery = np.moveaxis(records, -1, 0)
    return (
        (status == ft.STATES.index("completed"))
        & (phase <= 0.30)
        & (np.abs(ratio - 1) <= 0.05)
        & (peak <= limits)
        & (gap >= 0.68)
        & (error <= 0.005)
        & (delivery >= 0)
        & (delivery <= 1 + 2 * error + 1e-8)
    )


def features(records, limits):
    status, done, start, phase, ratio, peak, gap, error, delivery = np.moveaxis(records, -1, 0)
    ok = passed(records, limits)
    new = np.stack(
        (
            done,
            start / 0.3,
            phase / 0.3,
            (ratio - 1) / 0.05,
            peak / 10,
            peak / limits,
            gap / 0.68,
            error / 0.005,
            delivery,
            ok,
            ok * delivery,
        ),
        axis=-1,
    )
    new[status == 0] = 0.0
    bounded = np.clip(new, -2.0, 2.0)
    flags = np.eye(len(ft.STATES))[status.astype(int)]
    return np.concatenate([flags, bounded], axis=-1).astype(np.float32)


class Estimates:
    """Read-only full grid, indexed by physical locations and operating conditions."""

    def __init__(self, data):
        t = np.asarray(data)
        if t.shape != (*SHAPE, 9) or t.dtype != np.float64 or not np.isfinite(t).all():
            raise ValueError("Expected the full fast simulation grid")
        flat = t.reshape(-1, 9)
        status, done, start, phase, _, peak, gap, error, delivery = flat.T
        if (
            not np.isin(status, np.arange(len(ft.STATES))).all()
            or flat[status == 0].any()
            or ((done < 0) | (done > 1)).any()
            or (done[status == 3] != 1).any()
            or (done[status == 2] >= 1).any()
            or np.max(np.abs(start)) > 0.35
            or (np.abs(start) > phase).any()
            or phase.max() > 0.36
            or (peak < 0).any()
            or (gap < 0).any()
            or (error < 0).any()
            or (delivery < 0).any()
            or (delivery[status != 3] != 0).any()
            or not np.array_equal(t, np.round(t, 6))
        ):
            raise ValueError("Invalid approximate measurement")
        self.data = t.copy()
        self.data.setflags(write=False)

    def table(self):
        flat = self.data.reshape(-1, 9)
        columns = [
            pa.array(col, type=f.type)
            for col, f in zip(zip(*addresses(), strict=True), list(SCHEMA)[:6], strict=True)
        ]
        status = flat[:, 0].astype(int)
        columns.append(pa.array(np.asarray(ft.STATES)[status]))
        for i, k in enumerate(VALUES, 1):
            mask = status != 3 if k == "delivery_fraction" else status == 0
            columns.append(pa.array(flat[:, i], mask=mask))
        return pa.Table.from_arrays(columns, schema=SCHEMA)

    @classmethod
    def load(cls, path, *, sha256):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Different fast simulation table")
        t = pq.read_table(pa.BufferReader(raw), use_threads=False)
        if (
            t.schema != SCHEMA
            or t.schema.metadata != SCHEMA.metadata
            or len(t) != int(np.prod(SHAPE))
        ):
            raise ValueError("Wrong approximate measurement schema")
        status = [ft.STATES.index(k) for k in t["status"].to_pylist()]
        data = np.column_stack([status, *(t[k].fill_null(0.0).to_numpy() for k in VALUES)])
        result = cls(data.reshape(*SHAPE, 9))
        if not t.equals(result.table()):
            raise ValueError("Changed menu or missing readings")
        return result

    def lookup(self, requests):
        return self.data.reshape(-1, 9)[indices(requests)], np.array([r.support for r in requests])[
            :, None, None
        ]

    def predict(self, requests):
        """Predicted pass and credited delivery for all four trials per position."""
        raw, limits = self.lookup(requests)
        ok = passed(raw, limits)
        return ok, raw[..., -1] * ok

    def choose(self, requests):
        _, y = self.predict(requests)
        return np.argmax(y.mean(-1).round(10), axis=1)

    def inputs(self, requests, *, centroid=False):
        if centroid:
            raise ValueError("Fast Turns uses each action's own simulation")
        z = features(*self.lookup(requests))
        return z.reshape(len(requests), ta.N, cf.WIDTH)

    def batch(self, prompts, *, centroid=False):
        return self.inputs([encoding.parse(t) for t in prompts], centroid=centroid)
