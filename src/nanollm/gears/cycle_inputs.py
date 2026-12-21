"""Read player observations and frozen GPT-OSS states without access to full-cycle grades."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from atompile.snapshot import Snapshot

from . import screen
from .cycle_game import COUNT, ProposalSet
from .cycle_picker import WIDTH

TABLE = "inputs"
ROWS = {"train": 4800, "test": 96}
OPTIONS = pa.struct(
    dict(
        rank=pa.int32(),
        code=pa.string(),
        logp=pa.float64(),
        short=pa.struct(dict.fromkeys(screen.COLUMNS, pa.float64())),
    )
)
METADATA = pa.schema(
    dict(id=pa.string(), prompt=pa.string(), mesh=pa.string(), proposals=pa.list_(OPTIONS))
)
SCHEMA = METADATA.append(pa.field("hidden", pa.list_(pa.float32(), WIDTH)))


def signature(hidden):
    """Digest the exact BF16 payload in row order as little-endian uint16 words."""
    state = np.asarray(hidden)
    if (
        state.dtype != np.float32
        or state.ndim != 2
        or state.shape[1] != WIDTH
        or not len(state)
        or not np.isfinite(state).all()
    ):
        raise ValueError("Expected finite single-precision states, width 2880")
    bits = state.view(np.uint32)
    if (bits & 0xFFFF).any():
        raise ValueError("Inexact BF16 state")
    return hashlib.sha256((bits >> 16).astype("<u2").tobytes()).hexdigest()


@dataclass(frozen=True)
class Inputs:
    requests: tuple[ProposalSet, ...]
    meshes: tuple[str, ...]
    hidden: np.ndarray

    @property
    def sha256(self):
        return signature(self.hidden)

    def __post_init__(self):
        if (
            len(self.requests) != len(self.meshes)
            or len(self.hidden) != len(self.requests)
            or len({r.id for r in self.requests}) != len(self.requests)
            or any(
                not r.prompt.startswith(f"Drive {mesh}. ")
                for r, mesh in zip(self.requests, self.meshes, strict=True)
            )
        ):
            raise ValueError("Shuffled, incomplete or repeated prompt")
        signature(self.hidden)

    @classmethod
    def read(cls, snapshot: Snapshot, split):
        if split not in ROWS or not snapshot.schema(TABLE, split).equals(SCHEMA):
            raise ValueError("Wrong cycle observation schema")
        menus = []
        meshes = []
        arrays = []
        for batch in snapshot.batches(TABLE, split):
            if not batch.schema.equals(SCHEMA) or any(x.null_count for x in batch.columns):
                raise ValueError("Unexpected column or missing value")
            for row in batch.select(METADATA.names).to_pylist():
                menus.append(ProposalSet.from_row(row))
                meshes.append(row["mesh"])
            column = batch.column("hidden").flatten()
            if column.null_count:
                raise ValueError("Missing state value")
            arrays.append(column.to_numpy().reshape(len(batch), WIDTH))
        if len(menus) != ROWS[split]:
            raise ValueError("Unexpected number of player inputs")
        return cls(tuple(menus), tuple(meshes), np.concatenate(arrays, axis=0))

    def check_against(self, other):
        if (
            self.requests != other.requests
            or self.meshes != other.meshes
            or self.sha256 != other.sha256
        ):
            raise ValueError("Different player observations")

    def to_table(self):
        def row(q, mesh):
            return dict(
                id=q.id,
                prompt=q.prompt,
                mesh=mesh,
                proposals=[
                    dict(
                        rank=i + 1,
                        code=q.codes[i],
                        logp=q.logp[i],
                        short=dict(zip(screen.COLUMNS, q.short[i], strict=True)),
                    )
                    for i in range(COUNT)
                ],
            )

        labels = pa.Table.from_pylist(
            [row(q, m) for q, m in zip(self.requests, self.meshes, strict=True)], schema=METADATA
        )
        state = pa.FixedSizeListArray.from_arrays(pa.array(self.hidden.ravel()), WIDTH)
        return labels.append_column("hidden", state)
