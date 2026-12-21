"""Check and load the two one-dimensional support tables."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import geometry as g
from .dynamics import NODES, Support

TABLE = g.CAD.with_name("shafts.parquet")
PIN = "ff7a5df50c5e2cae574ffcae7f8f091784ea6153a9c4a7cc19e449a0f6fd1ce1"
NAMES = (
    "energy_ev",
    "fx_ev_a",
    "fy_ev_a",
    "fz_ev_a",
    "stator_ev",
    "rotor_ev",
    "gap_angstrom",
    "gap_ratio",
)
SCHEMA = pa.schema(
    [("tube", pa.string()), ("radians", pa.float64()), *((k, pa.float64()) for k in NAMES)]
)


def table(pair):
    x = np.vstack([pair.drive, pair.output])
    return pa.Table.from_pydict(
        dict(
            tube=np.repeat(["drive", "output"], NODES).tolist(),
            radians=np.tile(np.arange(NODES) * (2 * np.pi / NODES), 2),
            **dict(zip(NAMES, x.T, strict=True)),
        ),
        schema=SCHEMA,
    )


def load(path=TABLE, *, sha256=PIN):
    f = Path(path)
    if not f.is_file() or f.stat().st_size > 2_000_000:
        raise ValueError("Expected a support table")
    raw = f.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Different support table")
    tab = pq.ParquetFile(pa.BufferReader(raw)).read(use_threads=False)
    if (
        not tab.schema.equals(SCHEMA)
        or len(tab) != 2 * NODES
        or any(c.null_count for c in tab.columns)
    ):
        raise ValueError("Invalid support layout")
    x = np.column_stack([tab[k].to_numpy() for k in NAMES])
    pair = Support(x[:NODES], x[NODES:])
    if pair.bound() < 0.68 or not table(pair).equals(tab):
        raise ValueError("Unexpected support values or angular grid")
    return pair
