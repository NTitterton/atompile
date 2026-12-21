"""Portable Parquet with full geometry, all labels, and a small view for RL and evaluation."""

from dataclasses import asdict, fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import SPLITS, catalog
from .generate import read_cache
from .geometry import Bearing, Tube, bonds, build
from .lammps import PROBES, SAMPLES
from .mechanics import Metrics, metrics

METRIC_NAMES = [f.name for f in fields(Metrics)]
TRACE_NAMES = [
    "interaction_ev",
    "fx_ev_per_angstrom",
    "fy_ev_per_angstrom",
    "fz_ev_per_angstrom",
    "torque_ev_per_rad",
]
TRACES = {
    "probe_offsets_angstrom": pa.list_(pa.list_(pa.float64(), 3)),
    "angles_rad": pa.list_(pa.float64()),
    **{name: pa.list_(pa.list_(pa.float64())) for name in TRACE_NAMES},
    **dict.fromkeys(METRIC_NAMES, pa.float64()),
}
DATA_SCHEMA = pa.schema(
    {
        "id": pa.string(),
        "shaft": pa.string(),
        "sleeve": pa.string(),
        "register_angstrom": pa.float64(),
        "wall_gap_angstrom": pa.float64(),
        "shaft_atoms": pa.int32(),
        "sleeve_atoms": pa.int32(),
        "atomic_numbers": pa.list_(pa.int8()),
        "positions_angstrom": pa.list_(pa.list_(pa.float64(), 3)),
        "bond_index": pa.list_(pa.list_(pa.int32(), 2)),
        **TRACES,
    }
)


@lru_cache(maxsize=1024)
def tube_bonds(tube: Tube):
    return bonds(build(tube))


def traces(data, symmetry, probes=PROBES):
    n = data.shape[1]
    return {
        "probe_offsets_angstrom": probes,
        "angles_rad": (np.arange(n) * 2 * np.pi / (symmetry * n)).tolist(),
        **{name: data[:, :, i].tolist() for i, name in enumerate(TRACE_NAMES)},
        **asdict(metrics(data, probes)),
    }


def row(b: Bearing, data):
    shaft, sleeve = b.parts()
    return {
        "id": b.key,
        "shaft": b.shaft.key,
        "sleeve": b.sleeve.key,
        "register_angstrom": b.register,
        "wall_gap_angstrom": b.gap,
        "shaft_atoms": len(shaft),
        "sleeve_atoms": len(sleeve),
        "atomic_numbers": np.concatenate([shaft.numbers, sleeve.numbers]).tolist(),
        "positions_angstrom": np.vstack([shaft.xyz, sleeve.xyz]).tolist(),
        "bond_index": np.vstack([tube_bonds(b.shaft), tube_bonds(b.sleeve) + len(shaft)]).tolist(),
        **traces(data, b.shaft.n),
    }


def export_bearings(cache: Path, dest: Path):
    out = dest / "bearings"
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        buf = []
        tmp = out / f"{split}.tmp"
        with pq.ParquetWriter(tmp, DATA_SCHEMA, compression="zstd", use_dictionary=False) as writer:
            for b in catalog(split):
                buf.append(row(b, read_cache(cache, b)))
                if len(buf) == 32:
                    writer.write_table(pa.Table.from_pylist(buf, schema=DATA_SCHEMA))
                    buf.clear()
            if buf:
                writer.write_table(pa.Table.from_pylist(buf, schema=DATA_SCHEMA))
        tmp.replace(out / f"{split}.parquet")


def load_results(dest: Path, split: str) -> dict[Bearing, Metrics]:
    if split not in SPLITS:
        raise ValueError("Invalid split")
    table = pq.read_table(dest / "bearings" / f"{split}.parquet", columns=["id", *METRIC_NAMES])
    results = {Bearing.parse(r.pop("id")): Metrics(**r) for r in table.to_pylist()}
    if len(results) != len(table) or set(results) != set(catalog(split)):
        raise ValueError(f"Missing, repeated, or out-of-split actions in {split}")
    return results


def verify_bearings(dest: Path):
    seen = set()
    count = 0
    for split in SPLITS:
        expected = set(catalog(split))
        actual = set()
        table = pq.ParquetFile(dest / "bearings" / f"{split}.parquet")
        if not table.schema_arrow.equals(DATA_SCHEMA):
            raise ValueError("Unexpected bearing schema")
        for batch in table.iter_batches(batch_size=32):
            for r in batch.to_pylist():
                b = Bearing.parse(r["id"])
                if b in seen or b not in expected:
                    raise ValueError(f"Leak or duplicate {b.key}")
                data = np.stack([r[name] for name in TRACE_NAMES], axis=-1)
                if data.shape != (len(PROBES), SAMPLES, 5):
                    raise ValueError(f"Missing observations {b.key}")
                reconstructed = row(b, data)
                for key, value in r.items():
                    if isinstance(value, str):
                        same = value == reconstructed[key]
                    elif key in TRACE_NAMES:
                        continue
                    else:
                        same = np.allclose(value, reconstructed[key], atol=1e-9, rtol=1e-9)
                    if not same:
                        raise ValueError(f"Corrupt field {key} in {b.key}")
                actual.add(b)
                seen.add(b)
                count += 1
        if actual != expected:
            raise ValueError(f"Missing data in {split}")
    return count
