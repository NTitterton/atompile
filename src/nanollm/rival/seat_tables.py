"""Portable load measurements in shaft order. No simulator needed to inspect atoms."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

TRIAL = pa.schema(
    {
        "id": pa.int32(),
        "designs": pa.list_(pa.string()),
        "driver": pa.int8(),
        "output": pa.int8(),
        "spacing_a": pa.float64(),
        "axial_a": pa.float64(),
        "register": pa.int8(),
        "start_tooth": pa.int8(),
        "core_a": pa.float64(),
        "direction": pa.int8(),
        "torque_pn_nm": pa.float64(),
        "status": pa.string(),
        "passed": pa.bool_(),
        "failed": pa.list_(pa.string()),
        "initial_teeth": pa.float64(),
        "change_teeth": pa.float64(),
        "energy_before_ev": pa.float64(),
        "energy_after_ev": pa.float64(),
        "force_before_nn": pa.float64(),
        "force_after_nn": pa.float64(),
        "core_error_pn_nm": pa.float64(),
        "free_force_ev_a": pa.float64(),
        "evaluations": pa.int32(),
        "receipt": pa.string(),
        "arrays": pa.string(),
    }
)
FLOAT = pa.list_(pa.float64())
ATOMS = pa.schema(
    {
        "id": pa.int32(),
        "split_site": pa.int32(),
        "numbers": pa.list_(pa.int8()),
        "core": pa.list_(pa.bool_()),
        "bonds": pa.list_(pa.int32()),
        "start": FLOAT,
        "force": FLOAT,
        "loaded": FLOAT,
        "final_force": FLOAT,
        "history": FLOAT,
        "probe": FLOAT,
    }
)
SHAPES = dict(start=3, force=3, loaded=3, final_force=3, history=6, probe=2)


def key(items):
    digest = hashlib.sha256()
    for name in SHAPES:
        if name in items:
            values = items[name]
            if (
                values.dtype != np.float64
                or values.ndim != 2
                or values.shape[1] != SHAPES[name]
                or not np.isfinite(values).all()
            ):
                raise ValueError("Invalid endpoint or gradient array")
            digest.update(name.encode("ascii"))
            digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
            digest.update(np.asarray(values, dtype="<f8").tobytes())
    return digest.hexdigest()


def roles(study, j):
    return [
        f"{tag}/{kind}"
        for tag, idx in study["indices"].items()
        for kind in ("chosen", "intact")
        if idx[kind] == j
    ]


def encode(index, names, args, record, frame, arrays):
    build, install, sign, width = args
    case = install.trials()[int(sign < 0)]
    body = record["receipt"]
    result = body["result"]
    live = result["status"] == "measured"
    before = result.get("rigid", {})
    end = result.get("settled", {})
    row = dict(
        id=index,
        designs=names,
        driver=build.driver,
        output=build.follower,
        spacing_a=build.span + case["span_delta"],
        axial_a=build.axial + case["axial_delta"],
        register=build.clock,
        start_tooth=install.start,
        core_a=width,
        direction=sign,
        torque_pn_nm=case["load_pn_nm"],
        status=result["status"],
        passed=result["accepted"],
        failed=result["failed"],
        initial_teeth=body.get("initial", {}).get("phase"),
        change_teeth=result.get("delta_teeth"),
        energy_before_ev=float(arrays["history"][0, 0]) if live else None,
        energy_after_ev=float(arrays["history"][body["solver"]["index"], 0]) if live else None,
        force_before_nn=before.get("resultant_nn"),
        force_after_nn=end.get("resultant_nn"),
        core_error_pn_nm=end.get("core_error_pn_nm"),
        free_force_ev_a=end.get("free_ev_a"),
        evaluations=result.get("evaluations", 0),
        receipt=json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")),
        arrays=key(arrays),
    )
    atoms = dict(
        id=index,
        split_site=0 if frame is None else frame.split,
        numbers=None if frame is None else frame.numbers,
        core=None if frame is None else frame.fixed,
        bonds=None if frame is None else frame.edges.ravel(),
    )
    atoms.update({k: arrays[k].ravel() if k in arrays else None for k in SHAPES})
    return row, atoms


@dataclass(frozen=True)
class Measurement:
    trial: dict
    split: int
    numbers: np.ndarray | None
    core: np.ndarray | None
    bonds: np.ndarray | None
    arrays: dict

    @classmethod
    def read(cls, row, atoms):
        if row["id"] != atoms["id"]:
            raise ValueError("Mismatched trials")
        split = atoms["split_site"]
        present = {k for k in SHAPES if atoms[k] is not None}
        target = {"unseated": set(), "measured": set(SHAPES), "contact": {"start"}}[row["status"]]
        if present != target:
            raise ValueError("Inconsistent field availability")
        arrays = {k: np.asarray(atoms[k], dtype=np.float64).reshape(-1, SHAPES[k]) for k in present}
        if key(arrays) != row["arrays"]:
            raise ValueError("Changed positions, forces or history")
        if not split:
            if present or any(atoms[k] is not None for k in ("numbers", "core", "bonds")):
                raise ValueError("Missing particle split")
            return cls(row, 0, None, None, None, {})
        nums = np.asarray(atoms["numbers"], dtype=np.int8)
        mask = np.asarray(atoms["core"], dtype=bool)
        edges = np.asarray(atoms["bonds"], dtype=np.int32).reshape(-1, 2)
        n = len(nums)
        if (
            mask.shape != (n,)
            or not 0 < split < n
            or not mask[:split].any()
            or not mask[split:].any()
            or not np.isin(nums, [1, 6]).all()
            or edges.size == 0
            or edges.min() < 0
            or edges.max() >= n
            or np.any((edges[:, 0] < split) != (edges[:, 1] < split))
            or any(len(arrays[k]) != n for k in present - {"history", "probe"})
            or len(arrays.get("history", [])) != row["evaluations"]
            or "probe" in arrays
            and len(arrays["probe"]) != 2
        ):
            raise ValueError("Malformed fields or site indexing")
        return cls(row, split, nums, mask, edges, arrays)

    def verify(self, names, args, schedule):
        from . import loading as ex

        record = json.loads(self.trial["receipt"])
        if (
            record["key"] != schedule
            or record["task"] != ex.location(args)
            or ex.fingerprint(record["receipt"]) != record["content"]
        ):
            raise ValueError("Different task or observation")
        frame = ex.audit(args, record["receipt"], self.arrays)
        row, atoms = encode(self.trial["id"], names, args, record, frame, self.arrays)
        if row != self.trial or self.split != atoms["split_site"]:
            raise ValueError("Trial differs from recovered measurements")
        if frame is not None and not (
            np.array_equal(frame.numbers, self.numbers)
            and np.array_equal(frame.fixed, self.core)
            and np.array_equal(frame.edges, self.bonds)
        ):
            raise ValueError("Changed structure")
        return record


def measurements(db, split="test", *, offset=0, take=None):
    def rows(config):
        for batch in db.batches(config, split, offset=offset, take=take, batch_size=2):
            yield from batch.to_pylist()

    for i, (row, atoms) in enumerate(zip(rows("trials"), rows("atoms"), strict=True), offset):
        if row["id"] != i:
            raise ValueError("Unexpected order")
        yield Measurement.read(row, atoms)
