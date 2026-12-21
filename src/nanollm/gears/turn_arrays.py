"""Typed input and reward tables for the full 75-placement game, independent of Torch."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from atompile.tasks import fingerprint
from nanollm.drive_game import ACTIONS

from .cycle_inputs import signature

ROLES = ("train", "play", "validation", "test")
N = 75
WIDTH = 2880
SIZES = {"train": 4800, "play": 4800, "validation": 384, "test": 960}
CODES = tuple(ACTIONS)
CASES = ("nominal", "near", "far", "reverse")
RULE = dict(mean=0.75, worst=0.25, continuous=0.5, preference=0.5, margin=0.01)
# Fixed lists have the action as the outer index and condition as the inner index.
COLUMNS = {
    "states": dict(
        hidden=(np.float32, (WIDTH,)),
        native=(np.float32, (N,)),
        other_log_z=(np.float32, ()),
        max_other=(np.float32, ()),
    ),
    "short": dict(
        delivery=(np.float64, (N, 36)), passed=(np.bool_, (N, 36)), league=(np.float64, (N,))
    ),
    "cycles": dict(
        delivery=(np.float64, (N, 4)), passed=(np.bool_, (N, 4)), motion=(np.int32, (N, 4))
    ),
}
PROMPT = pa.schema(
    dict(
        id=pa.string(),
        mesh=pa.string(),
        prompt=pa.string(),
        details=pa.string(),
        cohort=pa.string(),
        position=pa.int32(),
    )
)


def column(dtype, shape):
    kind = pa.from_numpy_dtype(dtype)
    for size in reversed(shape):
        kind = pa.list_(kind, size)
    return kind


def schema(name):
    if name == "prompts":
        return PROMPT
    return pa.schema(dict(id=pa.string(), **{k: column(*v) for k, v in COLUMNS[name].items()}))


def values(arr, dtype, shape, n):
    if arr.dtype != dtype or arr.shape != (n, *shape) or not np.isfinite(arr).all():
        raise ValueError("Expected finite arrays at original precision and dimensions")
    flat = pa.array(arr.reshape(-1))
    for width in reversed(shape):
        flat = pa.FixedSizeListArray.from_arrays(flat, width)
    return flat


def pack(name, ids, **arrays):
    layout = COLUMNS[name]
    if arrays.keys() != layout.keys() or not ids or len(set(ids)) != len(ids):
        raise ValueError("Need unique IDs and exact reward or state fields")
    cols = [pa.array(ids, type=pa.string())]
    cols.extend(values(arrays[k], *v, len(ids)) for k, v in layout.items())
    return pa.Table.from_arrays(cols, schema=schema(name))


def unpack(name, table, ids):
    """Require exact request order and distinct, complete rows. Never silently reorder."""
    if (
        not table.schema.equals(schema(name))
        or table["id"].to_pylist() != list(ids)
        or not len(ids)
        or len(set(ids)) != len(ids)
        or table["id"].null_count
    ):
        raise ValueError("Changed schema or order of requests")
    out = {}
    for key, (dtype, shape) in COLUMNS[name].items():
        col = table[key].combine_chunks()
        for size in shape:
            if col.null_count or col.type.list_size != size:
                raise ValueError("Null or ragged lists")
            col = col.flatten()
        if col.null_count:
            raise ValueError("Missing array element")
        arr = col.to_numpy(zero_copy_only=False).reshape(len(ids), *shape)
        if arr.dtype != dtype or not np.isfinite(arr).all():
            raise ValueError("Expected finite values in original precision")
        out[key] = arr
    if name == "states":
        signature(out["hidden"])
        if (out["max_other"] > out["other_log_z"]).any():
            raise ValueError("Invalid vocabulary partition")
    else:
        y = out["delivery"]
        if (y < 0).any() or (y > 1.01000001).any() or np.any(y[~out["passed"]] != 0):
            raise ValueError("Invalid delivery or reward for a failed placement")
        if name == "cycles" and (out["motion"] < 0).any():
            raise ValueError("Invalid motion index")
    return out


def array_key(arr):
    data = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
    return hashlib.sha256(data.tobytes()).hexdigest()


def read(snapshot, role, name):
    if role not in ROLES or name not in ("prompts", *COLUMNS):
        raise ValueError("Unknown role or table")
    t = pa.Table.from_batches(list(snapshot.batches(name, role)))
    if not t.schema.equals(schema(name)) or len(t) != SIZES[role]:
        raise ValueError("Incompatible Full Turns release")
    return t


def utility(x):
    return RULE["mean"] * x.mean(-1) + RULE["worst"] * x.min(-1)


def duel(left, right):
    """Score aligned pairs of placements. The last axis indexes the same operating cases."""
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if (
        a.shape != b.shape
        or not a.ndim
        or a.shape[-1] not in (4, 36)
        or any(not np.isfinite(v).all() or (v < 0).any() or (v > 1.01000001).any() for v in (a, b))
    ):
        raise ValueError("Need corresponding credited deliveries")

    def verdict(x):
        return np.where(np.abs(x) > RULE["margin"] + np.finfo(float).eps, np.sign(x), 0.0)

    vote = RULE["mean"] * verdict(a - b).mean(-1) + RULE["worst"] * verdict(a.min(-1) - b.min(-1))
    return RULE["continuous"] * (utility(a) - utility(b)) + RULE["preference"] * vote


@dataclass(frozen=True)
class Game:
    """The caller decides which prompt to serve. Actions use three-character code strings."""

    questions: tuple[dict, ...]
    delivery: np.ndarray
    passed: np.ndarray

    def __post_init__(self):
        n = len(self.questions)
        if (
            not n
            or len({r["id"] for r in self.questions}) != n
            or any(fingerprint(r["prompt"]) != r["id"] for r in self.questions)
            or self.delivery.shape not in ((n, N, 4), (n, N, 36))
            or self.passed.dtype != np.bool_
            or self.passed.shape != self.delivery.shape
            or not np.isfinite(self.delivery).all()
            or (self.delivery[~self.passed] != 0).any()
            or (self.delivery < 0).any()
            or (self.delivery > 1.01000001).any()
        ):
            raise ValueError("Invalid set of placement episodes")

    @classmethod
    def open(cls, snapshot, role, *, horizon="cycles"):
        if horizon not in ("short", "cycles"):
            raise ValueError("Choose short or cycles")
        rows = tuple(read(snapshot, role, "prompts").to_pylist())
        data = unpack(horizon, read(snapshot, role, horizon), [r["id"] for r in rows])
        return cls(rows, data["delivery"], data["passed"])

    def __len__(self):
        return len(self.questions)

    def match(self, index, left, right):
        if type(index) is not int or not 0 <= index < len(self):
            raise ValueError("Invalid request number")
        if left not in CODES or right not in CODES:
            raise ValueError("Choose a three-character placement code")
        a, b = (self.delivery[index, CODES.index(c)] for c in (left, right))
        reward = float(duel(a, b))
        return (reward, -reward), (float(utility(a)), float(utility(b)))
