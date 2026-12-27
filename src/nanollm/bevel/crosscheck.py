"""Portable force and charge arrays in original atom order for Bevel Forces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from . import forcecheck as fc
from . import relaxed

PREDICTIONS = pa.schema(
    [
        ("state_id", pa.string()),
        ("source_sha256", pa.string()),
        ("prediction_sha256", pa.string()),
        ("energy_ev", pa.list_(pa.float64())),
        ("forces_ev_a", pa.list_(pa.float32())),
        ("charge_e", pa.list_(pa.float32())),
    ]
)


@dataclass(frozen=True)
class Prediction:
    frame: relaxed.Frame
    energy: np.ndarray
    forces: np.ndarray
    charges: np.ndarray

    def row(self):
        fc.validate(self.energy, self.forces, self.charges)
        return dict(
            state_id=self.frame.info["state_id"],
            source_sha256=self.frame.info["array_sha256"],
            prediction_sha256=fc.array_hash(self.energy, self.forces, self.charges),
            energy_ev=self.energy,
            forces_ev_a=self.forces.ravel(),
            charge_e=self.charges.ravel(),
        )

    def parent(self):
        f = self.frame
        if relaxed.array_id(f.positions, f.forces) != f.info["array_sha256"] or f.forces is None:
            raise ValueError("Mismatched state")
        return dict(f.info, positions_angstrom=f.positions.ravel(), forces_ev_a=f.forces.ravel())


def decode(frame, batch, i):
    if (
        batch.schema != PREDICTIONS
        or batch["state_id"][i].as_py() != frame.info["state_id"]
        or batch["source_sha256"][i].as_py() != frame.info["array_sha256"]
        or any(not c[i].is_valid for c in batch.columns)
    ):
        raise ValueError("Different state or incomplete prediction")
    e, f, q = (
        batch[name][i].values.to_numpy() for name in ("energy_ev", "forces_ev_a", "charge_e")
    )
    record = Prediction(frame, e, f.reshape(4, -1, 3), q.reshape(4, -1))
    if record.row()["prediction_sha256"] != batch["prediction_sha256"][i].as_py():
        raise ValueError("Changed force or charge arrays")
    return record


def predictions(db, *, offset=0, take=None):
    """Read a slice with frame, site order and typed value hashes verified."""
    stream = relaxed.frames(db, offset=offset, take=take)
    for batch in db.batches("predictions", "test", offset=offset, take=take, batch_size=4):
        for i in range(len(batch)):
            frame = next(stream, None)
            if frame is None:
                raise ValueError("Missing assembly coordinates")
            yield decode(frame, batch, i)
    if next(stream, None) is not None:
        raise ValueError("Missing assembly prediction")


def cold(db):
    stream = (row for batch in db.batches("states", "diagnostic") for row in relaxed.decode(batch))
    row = next(stream, None)
    if (
        row is None
        or next(stream, None) is not None
        or row.info["state_id"] != fc.settings()["checks"]["cold_id"]
    ):
        raise ValueError("Missing single cold control")
    return row
