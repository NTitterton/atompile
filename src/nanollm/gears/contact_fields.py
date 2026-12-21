"""Compress the unloaded force field of two unedited atomistic rotors, without running a drive."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from . import coordinate_inputs as coords
from .surface import AXIAL, CLOCKS, DEVIATION, LOW, Grid

PAIRS = tuple(sorted(LOW))
PHASES = (8, 16, 24, 32, 40)
MEASURES = (
    "min_gap",
    "mean_gap",
    "fraction_below_068",
    "mean_energy",
    "std_energy",
    "mean_force",
    "peak_force",
    "mean_output",
    "std_output",
    "rms_net",
    "peak_abs_net",
    "rms_change_net",
)
WIDTH = len(PHASES) * len(MEASURES)
SCALE = 1_000_000
SHAPE = (len(PAIRS), 25, len(AXIAL), len(CLOCKS))
SCHEMA = pa.schema(
    {
        "mesh": pa.string(),
        "span_angstrom": pa.float64(),
        "axial_angstrom": pa.float64(),
        "clock": pa.int16(),
        "millionths": pa.list_(pa.int32(), WIDTH),
    },
    metadata={
        b"scale": str(SCALE).encode(),
        b"layout": b"phase-major,measure-minor",
        b"phase_teeth": json.dumps(DEVIATION[list(PHASES)].tolist()).encode(),
        b"measures": json.dumps(MEASURES).encode(),
    },
)


def spacing(mesh):
    return 0.15 if mesh == "P6-P6" else 0.25


def spans(mesh):
    return np.round(LOW[mesh] + np.arange(25) * spacing(mesh), 4)


def reduce(contacts, ratio):
    """Summarize five fixed phases over the repeat. Input axes end with angle, phase and observable."""
    raw = np.asarray(contacts, dtype=np.float64)
    if (
        raw.ndim < 3
        or raw.shape[-2:] != (len(PHASES), 8)
        or raw.shape[-3] < 12
        or raw.shape[-3] % 12
        or not np.isfinite(raw).all()
        or not 0 < ratio <= 16
        or (raw[..., 6:] < 0).any()
    ):
        raise ValueError("Bad atomic contact scan")

    def bound(x, s):
        return x / (s + np.abs(x))

    def rms(x):
        return np.sqrt((x * x).mean(axis=-2))

    gap = np.minimum(1.5, raw[..., 7])
    energy = bound(raw[..., 0], 1.0)
    force = bound(np.sqrt((raw[..., 1:4] ** 2).sum(-1)) * EV_PER_ANGSTROM_TO_NN, 8.0)
    output = bound(raw[..., 5] * EV_TO_PN_NM, 810.0)
    net = bound((raw[..., 4] - ratio * raw[..., 5]) * EV_TO_PN_NM, 810.0)
    summaries = np.stack(
        (
            gap.min(-2),
            gap.mean(-2),
            (gap < 0.68).mean(-2),
            energy.mean(-2),
            energy.std(-2),
            force.mean(-2),
            force.max(-2),
            output.mean(-2),
            output.std(-2),
            rms(net),
            np.abs(net).max(-2),
            rms(np.roll(net, -1, axis=-2) - net),
        ),
        axis=-1,
    )
    if not np.isfinite(summaries).all() or np.max(np.abs(summaries)) > 2.000001:
        raise ValueError("Nonfinite or out-of-range field summary")
    return np.rint(summaries.reshape(*raw.shape[:-3], WIDTH) * SCALE).astype(np.int32)


def scan(grid: Grid, span, axial):
    """Compute only the sampled static contacts from atom coordinates, in v1 precision."""
    if grid.samples != 12:
        raise ValueError("Need 12 samples per tooth")
    pose = grid.mesh.poses(grid.turn[:, None], grid.clock + DEVIATION[list(PHASES)], span, axial)
    return grid.mesh.contacts(pose).astype(np.float32)


def addresses():
    """One canonical ordering for a release or for portable inference."""
    for key in PAIRS:
        for d in spans(key):
            for z in AXIAL:
                for clock in CLOCKS:
                    yield key, d, z, clock


def index(q):
    """Map the 75 offered placements to static observations by the actual mounting."""
    if q.mesh not in PAIRS:
        raise ValueError("Unknown gear pair")
    i = PAIRS.index(q.mesh)
    d, h, k = q.poses.T
    x = np.rint((d - LOW[q.mesh]) / spacing(q.mesh)).astype(int)
    y = np.rint(h - AXIAL[0]).astype(int)
    z = np.searchsorted(CLOCKS, k)
    if (
        any((a < 0).any() or (a >= n).any() for a, n in zip((x, y, z), SHAPE[1:], strict=True))
        or not np.allclose(spans(q.mesh)[x], d, rtol=0, atol=1e-9)
        or not np.array_equal(AXIAL[y], h)
        or not np.array_equal(np.asarray(CLOCKS)[z], k)
    ):
        raise ValueError("The placement is outside the measurements")
    ids = np.ravel_multi_index((i, x, y, z), SHAPE)
    if len(np.unique(ids)) != 75:
        raise ValueError("Repeated mounting")
    return ids


class Fields:
    """A 60-value observation for each of 9,750 placements, indexed without result tables."""

    def __init__(self, data):
        x = np.asarray(data)
        if x.shape != (*SHAPE, WIDTH) or x.dtype != np.int32:
            raise ValueError("Expected the complete fixed-point contact grid")
        values = x.reshape(-1, len(MEASURES))
        if (
            np.max(np.abs(values.astype(np.int64))) > 2 * SCALE
            or (np.delete(values, (3, 7), axis=1) < 0).any()
            or (values[:, 0] > values[:, 1]).any()
            or (values[:, 5] > values[:, 6]).any()
            or (values[:, 9] > values[:, 10]).any()
            or np.max(values[:, :2]) > 1.5 * SCALE
            or (np.abs(values[:, 2:11]) > SCALE).any()
        ):
            raise ValueError("Inconsistent field magnitudes")
        self.data = x.copy()
        self.data.setflags(write=False)
        self.centers = self.data.reshape(len(PAIRS), -1, WIDTH).mean(axis=1) / SCALE
        self.centers.setflags(write=False)

    def table(self):
        labels = list(zip(*addresses(), strict=True))
        data = pa.FixedSizeListArray.from_arrays(pa.array(self.data.ravel()), WIDTH)
        return pa.Table.from_arrays(
            [
                *(pa.array(v, type=f.type) for v, f in zip(labels, list(SCHEMA)[:4], strict=True)),
                data,
            ],
            schema=SCHEMA,
        )

    @classmethod
    def load(cls, path, *, sha256):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Unexpected contact observation table")
        tab = pq.read_table(pa.BufferReader(raw), use_threads=False)
        if (
            tab.schema != SCHEMA
            or tab.schema.metadata != SCHEMA.metadata
            or len(tab) != np.prod(SHAPE)
        ):
            raise ValueError("Changed contact schema")
        col = tab.column("millionths").combine_chunks()
        if col.null_count or col.values.null_count:
            raise ValueError("Missing contact value")
        grid = cls(col.values.to_numpy().reshape(*SHAPE, WIDTH))
        if not tab.equals(grid.table()):
            raise ValueError("Wrong order of mountings")
        return grid

    def inputs(self, requests, *, centroid):
        """Return one identical pair mean or the actual observation for each action."""
        keys = np.stack([index(q) for q in requests])
        if centroid:
            return self.centers[keys // int(np.prod(SHAPE[1:]))].astype(np.float32)
        return (self.data.reshape(-1, WIDTH)[keys] / SCALE).astype(np.float32)

    def batch(self, prompts, *, centroid):
        questions = [coords.parse(t) for t in prompts]
        return self.inputs(questions, centroid=centroid)
