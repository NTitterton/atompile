"""Construct independent input and private score tensors for batched contests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from atompile.curriculum import examples
from atompile.fetch import digest
from nanollm.posttrain.continuation import MACHINES
from nanollm.posttrain.moving_arena import game_for

from .env import Request, measurements
from .features import WIDTH, geometry


def briefs(root, role, *, drive=None):
    if role not in ("train", "play", "validation", "test"):
        raise ValueError(role)
    split = "train" if role == "play" else role
    rows, hashes = [], {}
    for task in MACHINES:
        path = (drive if task == "drive" and drive else root) / task / (role + ".parquet")
        info = json.loads(path.with_suffix(".json").read_bytes())
        hashes[task] = digest(path)
        if hashes[task] != info["sha256"] or info["role"] != role:
            raise ValueError("Changed input or role")
        batch = list(examples([path]))
        if not batch or any(e.task != task or e.split != split for e in batch):
            raise ValueError("Bad search split")
        rows += batch
    if len({e.id for e in rows}) != len(rows):
        raise ValueError("Repeated request")
    return rows, hashes


def weights(rows, mixture):
    by_task = {}
    for i, row in enumerate(rows):
        by_task.setdefault(row.task, {}).setdefault(row.group, []).append(i)
    if (
        set(mixture) != set(by_task)
        or not np.isclose(sum(mixture.values()), 1)
        or min(mixture.values()) <= 0
    ):
        raise ValueError("Unexpected mix of machine types")
    out = np.zeros(len(rows))
    for task, groups in by_task.items():
        for group in groups.values():
            out[group] = mixture[task] / (len(group) * len(groups))
    return torch.tensor(out * len(rows), dtype=torch.float32)


@dataclass
class Pool:
    rows: list
    public: torch.Tensor
    legal: torch.Tensor
    private: torch.Tensor
    weight: torch.Tensor
    inputs: dict

    def __len__(self):
        return len(self.rows)

    @classmethod
    def create(cls, rows, mix, inputs=None):
        n = len(rows)
        m = max(len(r.actions) for r in rows)
        x = np.zeros((n, m, WIDTH), dtype=np.float32)
        mask = np.zeros((n, m), dtype=bool)
        y = np.zeros((n, m, 6), dtype=np.float32)
        for i, r in enumerate(rows):
            k = len(r.actions)
            x[i, :k] = geometry(Request.from_example(r))
            game = game_for(r)
            if r.actions != game.actions or r.answer != game.teacher:
                raise ValueError("Changed action labels")
            y[i, :k] = measurements(game)
            mask[i, :k] = True
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite score table")
        return cls(
            rows,
            torch.from_numpy(x),
            torch.from_numpy(mask),
            torch.from_numpy(y),
            weights(rows, mix),
            inputs or {},
        )

    @classmethod
    def load(cls, role, mix, root=Path(".local/trial"), *, drive=None, limit=None):
        rows, hashes = briefs(root, role, drive=drive)
        if limit:
            rows = [e for key in MACHINES for e in [x for x in rows if x.task == key][:limit]]
        return cls.create(rows, mix, hashes)

    def subset(self, ids):
        return self.public[ids], self.legal[ids], self.private[ids]


def separate(train, play, validation):
    used = train.rows + play.rows + validation.rows
    if (
        len({e.id for e in used}) != len(used)
        or {e.group for e in train.rows} != {e.group for e in play.rows}
        or {e.group for e in train.rows} & {e.group for e in validation.rows}
        or any(e.split != "train" for e in train.rows + play.rows)
        or any(e.split != "validation" for e in validation.rows)
    ):
        raise ValueError("Overlapping prompts, wrong split or missing geometry")
