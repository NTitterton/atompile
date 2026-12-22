"""The recorded game between eight assembled drives and four operating conditions.

A player gets a printed request, its recorded language-model state and candidate
features. Neither player sees realized installation errors or measured outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile.snapshot import Snapshot

from . import joint, turn_state
from . import joint_motion as jm
from . import joint_picker as jp
from . import joint_trials as trial
from . import turn_arrays as ta

SPLITS = ("train", "validation", "test")
INPUTS = {
    "actions": (np.int16, (joint.N,)),
    "request": (np.float32, (len(jp.CONTEXT),)),
    "hidden": (np.float32, (jp.HIDDEN,)),
    "candidates": (np.float32, (joint.N, len(jp.FEATURES))),
}
TARGETS = {
    "credit": (np.float64, (joint.N, len(ta.CASES))),
    "passed": (np.bool_, (joint.N, len(ta.CASES))),
}
CONTEXT = {
    b"kind": b"atompile-joint-game-v1",
    b"protocol": joint.PIN.encode(),
    b"menu": joint.MENU_PIN.encode(),
    b"conditions": " ".join(ta.CASES).encode(),
}


def schema(request):
    layout = INPUTS if request else TARGETS
    head = list(ta.PROMPT) if request else [pa.field("id", pa.string())]
    return pa.schema(
        [*head, *(pa.field(k, ta.column(*dimensions)) for k, dimensions in layout.items())],
        metadata=CONTEXT,
    )


def unpack(table, request):
    # Compliant Parquet nested-list encoding renames Arrow's "item" child to "element".
    if table.schema != schema(request) or table.schema.metadata != CONTEXT or not len(table):
        raise ValueError("Unexpected joint design table")
    if any(c.null_count for c in table.columns):
        raise ValueError("Missing field in the joint game")
    out = {}
    for key, (dtype, shape) in (INPUTS if request else TARGETS).items():
        arr = table[key].combine_chunks()
        for length in shape:
            if arr.type.list_size != length or arr.null_count:
                raise ValueError("Ragged or null measurements")
            arr = arr.flatten()
        flat = arr.to_numpy(zero_copy_only=False)
        if arr.null_count or flat.dtype != dtype or not np.isfinite(flat).all():
            raise ValueError("Bad game data")
        out[key] = flat.reshape(len(table), *shape)
    return out


def index(value, n):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or not 0 <= value < n
    ):
        raise ValueError("Choose a valid zero-based action or request")
    return int(value)


def library(name):
    if not isinstance(name, str) or name not in joint.LIBRARIES:
        raise ValueError("Expected suggested or matched library")
    return joint.LIBRARIES[name]


def read(db, split, name):
    """Use only the requested shards after checking their manifest entries."""
    if split not in SPLITS or name not in ("requests", "payoffs"):
        raise ValueError("Choose a joint design table and split")
    n = trial.SIZES[trial.STAGES.index(split)]
    if db.counts[name][split] != n:
        raise ValueError("Incomplete installation set")
    return pa.Table.from_batches(list(db.batches(name, split, batch_size=n)))


@dataclass(frozen=True)
class Requests:
    rows: tuple
    actions: np.ndarray
    inputs: jp.Inputs

    def __post_init__(self):
        actions = self.actions
        if (
            not self.rows
            or len(set(self.ids)) != len(self.rows)
            or actions.shape != (len(self.rows), joint.N)
            or actions.dtype != np.int16
            or actions.min() < 0
            or actions.max() >= len(ta.CODES)
            or len(self.inputs.request) != len(self.rows)
        ):
            raise ValueError("Need one position per program on every request")
        for i, r in enumerate(self.rows):
            key = turn_state.metadata(r["prompt"], r["details"])["row"]
            item = jm.coordinate_inputs.parse(r["prompt"])
            if key["mesh"] != joint.PAIR or any(r[k] != v for k, v in key.items()):
                raise ValueError("Wrong printed prompt or request identity")
            if not np.array_equal(self.inputs.request[i], np.asarray(item.values, np.float32)):
                raise ValueError("Request features disagree with text")
            left = jp.FEATURES.index(jm.coordinate_inputs.MOVE_FEATURES[0])
            right = left + len(jm.coordinate_inputs.MOVE_FEATURES)
            moves = item.moves(True)[actions[i]].astype(np.float32)
            if not np.array_equal(self.inputs.assemblies[i, :, left:right], moves):
                raise ValueError("Geometry does not match the proposed mountings")

    @property
    def ids(self):
        return [r["id"] for r in self.rows]

    def table(self):
        t = pa.Table.from_pylist(self.rows, schema=ta.PROMPT)
        arrays = (self.actions, self.inputs.request, self.inputs.state, self.inputs.assemblies)
        cols = [
            ta.values(x, *dims, len(t)) for x, dims in zip(arrays, INPUTS.values(), strict=True)
        ]
        return pa.Table.from_arrays([*t.columns, *cols], schema=schema(True))

    def code(self, row, program):
        i = index(row, len(self.rows))
        m = index(program, joint.N)
        return ta.CODES[self.actions[i, m]]

    @classmethod
    def decode(cls, table):
        u = unpack(table, True)
        rows = tuple(table.select(ta.PROMPT.names).to_pylist())
        return cls(rows, u["actions"], jp.Inputs(u["request"], u["hidden"], u["candidates"]))

    @classmethod
    def open(cls, folder, *, sha256, split="train"):
        if not sha256:
            raise ValueError("Require a manifest digest")
        db = Snapshot(Path(folder), sha256=sha256)
        part = cls.decode(read(db, split, "requests"))
        study, _ = trial.protocol()
        lo, hi = study["split"][split]
        if not all(lo <= r["position"] <= hi for r in part.rows):
            raise ValueError("Unexpected installation split")
        return part


@dataclass(frozen=True)
class Game:
    requests: Requests
    credit: np.ndarray
    passed: np.ndarray

    def __post_init__(self):
        if (
            self.credit.shape != (len(self.requests.rows), joint.N, len(ta.CASES))
            or self.credit.dtype != np.float64
            or self.passed.shape != self.credit.shape
            or self.passed.dtype != np.bool_
            or (self.credit[~self.passed] != 0.0).any()
        ):
            raise ValueError("Invalid launch returns or failed launch with positive credit")
        trial.utility(self.credit)

    def __len__(self):
        return len(self.requests.rows)

    def table(self):
        return pa.Table.from_arrays(
            [
                pa.array(self.requests.ids),
                ta.values(self.credit, *TARGETS["credit"], len(self)),
                ta.values(self.passed, *TARGETS["passed"], len(self)),
            ],
            schema=schema(False),
        )

    @classmethod
    def decode(cls, requests, table):
        z = unpack(table, False)
        if table["id"].to_pylist() != requests.ids:
            raise ValueError("Misaligned physical outcomes")
        return cls(requests, z["credit"], z["passed"])

    @classmethod
    def open(cls, folder, *, sha256, split="train"):
        prompts = Requests.open(folder, sha256=sha256, split=split)
        db = Snapshot(Path(folder), sha256=sha256)
        return cls.decode(prompts, read(db, split, "payoffs"))

    def matrices(self, menu="suggested"):
        """Return one 8 by 4 zero-sum payoff matrix per installation."""
        return trial.game(self.credit[:, library(menu)])

    def score(self, programs, menu="suggested"):
        """Evaluate a batch of global program numbers against the worst pure stress."""
        p = np.asarray(programs)
        if (
            p.shape != (len(self),)
            or p.dtype.kind not in "iu"
            or not np.isin(p, library(menu)).all()
        ):
            raise ValueError("Expected a valid global program number on each request")
        x = np.arange(len(self))
        d = self.credit[x, p]
        mask = self.passed[x, p]
        return dict(
            requests=len(self),
            complete=int(mask.all(1).sum()),
            passed=int(mask.sum()),
            utility=float(trial.utility(d).mean()),
            delivery=float(d.mean()),
            worst=float(d.min(1).mean()),
        )

    def play(self, row, action, condition, menu="suggested"):
        """Map a menu-local designer choice to its global pair of cuts and XYZ code."""
        i = index(row, len(self))
        m = library(menu)[index(action, 8)]
        k = index(condition, len(ta.CASES))
        d = self.credit[i, m]
        return float(trial.game(d)[k]), dict(
            request_id=self.requests.rows[i]["id"],
            program=m,
            driver_cut=jm.catalog()[m][0],
            follower_cut=jm.catalog()[m][1],
            code=self.requests.code(i, m),
            case=ta.CASES[k],
            passed=self.passed[i, m].tolist(),
            credit=d.tolist(),
            utility=float(trial.utility(d)),
        )
