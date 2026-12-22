"""Approximate motion over an explicitly indexed family of edited S8 and H16 gears."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile import resources

from . import coordinate_inputs, fast_command, joint, motion_language, turn_exam, turn_head
from . import fast_estimates as fe
from . import turn_arrays as ta
from .fast_picker import FastPicker

ROOT = resources.DRIVE_PREVIEW.parents[2]
TABLE = ROOT / "examples/drive/joint-estimates.parquet"
PAIR_INDEX = fe.cf.PAIRS.index(joint.PAIR)
SHAPE = (joint.N, *fe.SHAPE[1:], 9)
ROWS = int(np.prod(fe.SHAPE[1:]))
SCHEMA = pa.schema(
    [pa.field(k, pa.int8()) for k in ("program", "driver_cut", "follower_cut")] + list(fe.SCHEMA),
    metadata={
        **fe.SCHEMA.metadata,
        b"kind": b"atompile-joint-estimates-v1",
        b"edit_menu": joint.MENU_PIN.encode(),
        b"protocol": joint.PIN.encode(),
    },
)


@lru_cache(maxsize=1)
def catalog():
    raw = (ROOT / joint.MENU).read_bytes()
    if hashlib.sha256(raw).hexdigest() != joint.MENU_PIN:
        raise ValueError("Different tooth edits")
    return tuple(tuple(r["cuts"]) for r in json.loads(raw)["programs"])


def questions():
    """Read only S8–H16 entries from the shipped prompt and state tables."""
    rows = turn_exam.questions()
    indices = [i for i, q in enumerate(rows) if q["mesh"] == joint.PAIR]
    if len(indices) != 320:
        raise ValueError("Incomplete brief set")
    return [rows[i] for i in indices], turn_head.states_for(rows)["hidden"][indices]


@lru_cache(maxsize=1)
def addresses():
    rows = [item for item in fe.addresses() if item[0] == joint.PAIR]
    return [
        pa.array(x, type=f.type)
        for x, f in zip(zip(*rows, strict=True), list(fe.SCHEMA)[:6], strict=True)
    ]


def encode(i, values):
    flat = values.reshape(ROWS, 9)
    ids = [pa.repeat(pa.scalar(k, type=pa.int8()), ROWS) for k in (i, *catalog()[i])]
    status = flat[:, 0].astype(int)
    columns = [pa.array(np.asarray(fe.ft.STATES)[status])]
    for j, k in enumerate(fe.VALUES, 1):
        columns.append(
            pa.array(flat[:, j], mask=status == 0 if k != "delivery_fraction" else status != 3)
        )
    return pa.Table.from_arrays(ids + addresses() + columns, schema=SCHEMA)


class Bank:
    """Store one copy of the motions. Sample with the original physical coordinates."""

    def __init__(self, values):
        values = np.asarray(values)
        if values.shape != SHAPE or values.dtype != np.float64:
            raise ValueError("Expected a full 15-pair grid")
        self.data = values.copy()
        self.data.setflags(write=False)
        # Apply the exact same numeric checks as the unedited bank, ten at a time.
        n = fe.SHAPE[0]
        for i in range(0, joint.N, n):
            block = np.zeros((*fe.SHAPE, 9))
            pack = self.data[i : i + n]
            block[: len(pack)] = pack
            fe.Estimates(block)
        if not np.array_equal(self.data[0], fast_command.grid().data[PAIR_INDEX]):
            raise ValueError("Changed intact estimates")

    def table(self):
        return pa.concat_tables([encode(i, arr) for i, arr in enumerate(self.data)])

    @classmethod
    def open(cls, path, *, sha256):
        src = Path(path)
        if src.stat().st_size > 40_000_000:
            raise ValueError("Excessive forecast file")
        raw = src.read_bytes()
        if not sha256 or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Different forecast file")
        return cls.decode(pq.read_table(pa.BufferReader(raw), use_threads=False))

    @classmethod
    def decode(cls, t):
        if not t.schema.equals(SCHEMA, check_metadata=True) or len(t) != ROWS * joint.N:
            raise ValueError("Wrong joint measurement schema")
        state = [fe.ft.STATES.index(v) for v in t["status"].to_pylist()]
        flat = np.column_stack([state, *(t[k].fill_null(0.0).to_numpy() for k in fe.VALUES)])
        result = cls(flat.reshape(SHAPE))
        if not t.equals(result.table()):
            raise ValueError("Changed programs, addresses or nulls")
        return result

    def modified(self, m):
        if type(m) is not int or not 0 <= m < joint.N:
            raise ValueError("Unknown tooth program")
        grid = np.zeros((*fe.SHAPE, 9))
        grid[PAIR_INDEX] = self.data[m]
        return fe.Estimates(grid)

    def lookup(self, items, moves):
        """Return four motions for each selected position per program."""
        if any(q.mesh != joint.PAIR for q in items):
            raise ValueError("Expected an S8-H16 request")
        moves = np.asarray(moves)
        if (
            moves.dtype.kind not in "iu"
            or moves.shape != (len(items), joint.N)
            or (moves < 0).any()
            or (moves >= ta.N).any()
        ):
            raise ValueError("Expected one mounting per brief and program")
        ix = fe.indices(items) - ROWS * PAIR_INDEX
        if ix.min() < 0 or ix.max() >= ROWS:
            raise ValueError("Unexpected location")
        take = ix[np.arange(len(items))[:, None], moves]
        return self.data.reshape(joint.N, ROWS, 9)[np.arange(joint.N)[None, :, None], take]


def estimates(scores, indices):
    """First maximum in program, XYZ order at the original ten decimal places."""
    pool = np.array(indices)
    subset = scores[:, pool, :]
    winner = np.argmax(subset.round(10).reshape(len(scores), -1), axis=1)
    p, m = np.divmod(winner, ta.N)
    return np.stack((pool[p], m), axis=1)


def propose(bank, prompts, hidden):
    """Give each edit new forecast inputs, keeping all three learned selectors frozen."""
    items = [coordinate_inputs.parse(p) for p in prompts]
    if not items or any(q.mesh != joint.PAIR for q in items):
        raise ValueError("Only S8-H16 joint requests are supported")
    base = motion_language.load("motion.direct")
    picks = np.zeros((len(items), joint.N), dtype=np.int64)
    scores = np.zeros((len(items), joint.N, ta.N))
    margins = np.zeros_like(picks, dtype=float)
    for m in range(joint.N):
        grid = bank.modified(m)
        model = FastPicker("fast_gpt", base._weights, grid)
        probabilities = model.predict(prompts, hidden=hidden)
        if not m and not np.array_equal(probabilities, base.predict(prompts, hidden=hidden)):
            raise ValueError("Changed stock selector")
        picks[:, m] = np.argmax(probabilities.round(10), axis=1)
        top = np.sort(probabilities, axis=1)
        margins[:, m] = top[:, -1] - top[:, -2]
        scores[:, m] = grid.predict(items)[1].mean(-1)
    physical = np.stack([estimates(scores, x) for x in [(0,), *joint.LIBRARIES.values()]], axis=1)
    return picks, physical, margins
