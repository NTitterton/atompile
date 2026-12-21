"""Recover exact all-atom force records, keeping the common starting pose only once."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from . import data, elastic

N = 10092
SUPPORTS = ("anchors", "tubes")
VECTORS = pa.list_(pa.float64())
STATE = pa.schema(
    [
        ("state_id", pa.string()),
        ("peak", pa.int32()),
        ("case", pa.int32()),
        ("stage", pa.string()),
        ("source_design", pa.int32()),
        ("direction", pa.int8()),
        ("design", pa.int32()),
        ("support", pa.string()),
        ("pose_ps", pa.float64()),
        ("angle_a_rad", pa.float64()),
        ("angle_b_rad", pa.float64()),
        ("energy_ev", pa.float64()),
        ("positions_angstrom", VECTORS),
        ("forces_ev_a", VECTORS),
        ("array_sha256", pa.string()),
    ]
)


def reference():
    sites, bonds = data.pieces()
    for mode in SUPPORTS:
        sites = sites.append_column("fixed_" + mode, pa.array(elastic.restraints(mode)))
    return sites, bonds


def array_id(x, f):
    h = hashlib.sha256()
    for v in (x, f):
        if v is None:
            continue
        if v.shape != (N, 3) or not np.isfinite(v).all():
            raise ValueError("Expected one complete array")
        h.update(np.ascontiguousarray(v, dtype="<f8"))
    return h.hexdigest()


def ident(peak, index, mode):
    return f"{peak:03d}-{index:04d}-{mode}"


def state(frame, row, fields, *, settled):
    j = row["job"]
    k = frame["key"]
    if k != row["pose"]:
        raise ValueError("Unmatched launch")
    solver = row.get("solver")
    if settled and solver is None:
        raise ValueError("No relaxed pose")
    mode = j["mode"] if settled else "rigid"
    x = fields["relaxed" if settled else "start"]
    f = fields.get("final_force" if settled else "force")
    if (solver is not None) != (f is not None):
        raise ValueError("Missing force or energy")
    e = None if solver is None else solver["final_ev" if settled else "energy_ev"]
    return dict(
        state_id=ident(j["peak"], j["index"], mode),
        peak=j["peak"],
        case=k["case"],
        stage=k["stage"],
        source_design=k["source"],
        direction=k["direction"],
        design=j["index"],
        support=mode,
        pose_ps=frame["ps"],
        angle_a_rad=frame["alpha"],
        angle_b_rad=frame["beta"],
        energy_ev=e,
        positions_angstrom=x.ravel(),
        forces_ev_a=None if f is None else f.ravel(),
        array_sha256=array_id(x, f),
    )


@dataclass(frozen=True)
class Frame:
    info: dict
    positions: np.ndarray
    forces: np.ndarray | None


def decode(batch):
    if not STATE.equals(batch.schema):
        raise ValueError("Changed state table")
    for i in range(len(batch)):
        info = {
            k: batch[k][i].as_py()
            for k in STATE.names
            if k not in ("positions_angstrom", "forces_ev_a")
        }
        if info["state_id"] != ident(info["peak"], info["design"], info["support"]) or info[
            "support"
        ] not in ("rigid", *SUPPORTS):
            raise ValueError("Changed frame identity")
        x = batch["positions_angstrom"][i].values.to_numpy().reshape(-1, 3)
        raw = batch["forces_ev_a"][i]
        f = raw.values.to_numpy().reshape(-1, 3) if raw.is_valid else None
        if (
            (f is None) != (info["energy_ev"] is None)
            or (f is None and info["support"] != "rigid")
            or array_id(x, f) != info["array_sha256"]
        ):
            raise ValueError("Changed geometry or force")
        yield Frame(info, x, f)


def frames(db, *, take=None, offset=0):
    """Read just this part of the table, one group of coordinates at a time."""
    for batch in db.batches("states", "test", take=take, offset=offset, batch_size=9):
        yield from decode(batch)


def pairs(db):
    """Stream both supported relaxations of each rigid geometry with shared initial data."""
    contacts = (r for batch in db.batches("contacts", "test") for r in batch.to_pylist())
    stream = frames(db)
    old = set()
    while (initial := next(stream, None)) is not None:
        spec = initial.info
        if spec["support"] != "rigid" or spec["state_id"] in old:
            raise ValueError("Expected distinct rigid states")
        old.add(spec["state_id"])
        for mode in SUPPORTS:
            edge = next(contacts, None)
            if edge is None or edge["from_state"] != spec["state_id"] or edge["support"] != mode:
                raise ValueError("Unpaired relaxation")
            final = None
            if edge["to_state"] is not None:
                final = next(stream, None)
                if (
                    final is None
                    or final.info["state_id"] != edge["to_state"]
                    or final.info["support"] != mode
                ):
                    raise ValueError("Missing end state")
                for k in (
                    "peak",
                    "case",
                    "stage",
                    "source_design",
                    "direction",
                    "design",
                    "pose_ps",
                    "angle_a_rad",
                    "angle_b_rad",
                ):
                    if spec[k] != final.info[k]:
                        raise ValueError("Changed condition during relaxation")
            if (initial.forces is None) != (final is None) or (
                final is None and not edge["excluded"]
            ):
                raise ValueError("Unexpected missing forces")
            yield edge, initial, final
    if not old or next(contacts, None) is not None:
        raise ValueError("Unmatched records")
