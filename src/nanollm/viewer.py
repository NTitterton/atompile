"""Offline, single-file viewer for the measured rigid rotation of a proposed design."""

import json
from pathlib import Path

import numpy as np

from .geometry import Bearing, bonds
from .lammps import PROBES
from .mechanics import EV_TO_PN_NM


def write_viewer(path: Path, b: Bearing, values: np.ndarray):
    left, right = b.parts()
    data = {
        "id": b.key,
        "shaft": b.shaft.key,
        "sleeve": b.sleeve.key,
        "orders": b.shaft.n,
        "counts": [len(left), len(right)],
        "offsets": PROBES,
        "pos": np.vstack([left.xyz, right.xyz]).round(6).tolist(),
        "z": np.concatenate([left.numbers, right.numbers]).tolist(),
        "bonds": np.vstack([bonds(left), bonds(right) + len(left)]).tolist(),
        "energy": ((values[:, :, 0] - values[:, :, 0].min(axis=1, keepdims=True)) * 1000)
        .round(9)
        .tolist(),
        "torque": (values[:, :, 4] * EV_TO_PN_NM).round(8).tolist(),
    }
    text = Path(__file__).with_name("viewer.html").read_text()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path.write_text(text.replace("__BEARING_DATA__", payload))
