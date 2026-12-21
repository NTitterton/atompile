"""Read recorded launches without the integrator or any simulator binaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.atlas import referenced
from atompile.snapshot import Snapshot

from . import governor as gv

SENSORS = gv.COLUMNS[:-1]
OUTGOING = (
    "next_gain",
    "net_input_ev",
    "positive_input_ev",
    "min_phase_teeth",
    "max_phase_teeth",
    "min_clearance",
    "peak_driver_nn",
    "peak_follower_nn",
    "peak_phase_tick",
    "first_over_tick",
    "over_count",
    "excursions",
)
TICKS = OUTGOING[-4:]
TABLE = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("sample", pa.int32(), nullable=False),
        pa.field("terminal", pa.bool_(), nullable=False),
        *(pa.field(k, pa.float64(), nullable=False) for k in SENSORS),
        *(pa.field(k, pa.int32() if k in TICKS else pa.float64()) for k in OUTGOING),
    ]
)


@dataclass(frozen=True)
class Launch:
    """An observed path. Each row t of state precedes action t and interval t."""

    info: dict
    state: dict
    action: np.ndarray
    interval: dict

    def __len__(self):
        return len(self.action)

    def speeds(self):
        """Two signed speed fractions, including the final observation without an action."""
        target = self.info["target_driver_rad_ps"]
        ratio = self.info["ratio"]
        return np.stack(
            (
                self.state["driver_rad_ps"] / target,
                self.state["follower_rad_ps"] / (-target * ratio),
            ),
            axis=-1,
        )

    def transitions(self):
        """Current speed inputs, command and subsequent readings. No link across episodes."""
        u = self.speeds()
        return u[:-1], self.action, u[1:]


def decode(info, table):
    n = info["readings"]
    if (
        n < 1
        or table.schema != TABLE
        or len(table) != n + 1
        or table["id"].to_pylist() != [info["id"]] * (n + 1)
        or not np.array_equal(table["sample"].to_numpy(), np.arange(n + 1))
        or table["terminal"].to_pylist() != [False] * n + [True]
    ):
        raise ValueError("Broken episode order")
    state = {}
    interval = {}
    for name in SENSORS:
        a = table[name].to_numpy()
        if table[name].null_count or not np.isfinite(a).all():
            raise ValueError("Missing boundary state")
        state[name] = a
    for name in OUTGOING:
        col = table[name]
        if col.null_count != 1 or col[-1].is_valid:
            raise ValueError("Only the final action and interval must be null")
        a = col.slice(0, n).to_numpy()
        if not np.isfinite(a).all():
            raise ValueError("Missing interval measure")
        interval[name] = a
    launch = Launch(dict(info), state, interval.pop("next_gain"), interval)
    ctrl = gv.Governor(info["interval_ps"], info["speed_gain"], info["relative_gain"])
    if (
        not np.allclose(state["time_ps"], np.arange(n + 1) * ctrl.interval_ps, rtol=0, atol=1e-11)
        or info["steps"] != n * ctrl.stride(info["dt_ps"], info["steps"])
        or gv.signature(launch.action) != info["action_sha256"]
        or not np.allclose(
            ctrl.read(*launch.speeds()[:-1].T, info["gain"]), launch.action, rtol=0, atol=5e-13
        )
    ):
        raise ValueError("Invalid sample clock or control law")
    return launch


class Library:
    """One Parquet row group per episode. Load one trajectory at a time."""

    def __init__(self, folder, *, sha256):
        base = Snapshot(folder, sha256=sha256)

        def file(name):
            parts = list(base.shards(name, "train"))
            if len(parts) != 1:
                raise ValueError("Expected one archive per configuration")
            key, _, count = parts[0]
            f = pq.ParquetFile(referenced(base.root, base.files, key))
            if f.metadata.num_rows != count:
                raise ValueError("Mismatched row count")
            return f

        rows = file("episodes").read(use_threads=False).to_pylist()
        samples = file("samples")
        if (
            len(set(q["id"] for q in rows)) != len(rows)
            or samples.schema_arrow != TABLE
            or samples.metadata.num_row_groups != len(rows)
            or any(
                r["offset"] != i or samples.metadata.row_group(i).num_rows != r["readings"] + 1
                for i, r in enumerate(rows)
            )
        ):
            raise ValueError("Unmatched trajectory index")
        self._samples = samples
        self._episodes = {q["id"]: q for q in rows}
        self.sha256 = base.sha256

    def __len__(self):
        return len(self._episodes)

    def episodes(self, **filters):
        if not set(filters) <= next(iter(self._episodes.values())).keys():
            raise ValueError("Unknown launch field")
        return [
            dict(q) for q in self._episodes.values() if all(q[k] == v for k, v in filters.items())
        ]

    def __getitem__(self, key):
        record = self._episodes[key]
        batch = self._samples.read_row_group(record["offset"], use_threads=False)
        return decode(record, batch)
