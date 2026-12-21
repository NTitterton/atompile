"""Group the cached microbatches without altering the native causal padding layout."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from atompile.fetch import digest

from .adapter import check_disjoint, targets
from .boundaries import Prepared
from .continuation import MACHINES
from .encode import ACTIONS
from .learn import probabilities


def family(task):
    return task if task in MACHINES else "science"


@dataclass
class Part:
    source: Prepared
    ids: torch.Tensor
    science: bool

    def __len__(self):
        return len(self.ids)


class Mix:
    def __init__(self, datasets, device):
        self.rows = []
        self.info = []
        self.parts = []
        self.device = device
        for ds in datasets:
            self.info.append(ds.signature)
            types = {family(e.task) for e in ds.rows}
            if len(types) != 1:
                raise ValueError("Each file must belong to a single task family")
            for b in ds.batches:
                ids = torch.tensor([len(self.rows) + i for i in b.indexes], device=device)
                self.parts.append(Part(b, ids, types == {"science"}))
            self.rows.extend(ds.rows)
        self.allowed, self.target = targets(self.rows, device)
        if not self.rows or len({e.id for e in self.rows}) != len(self.rows):
            raise ValueError("Empty or duplicate examples")

    @classmethod
    def read(cls, plan, role, device="cuda"):
        sources = plan.sources([role])
        for path, split in sources:
            group = path.parent.name
            if group in MACHINES:
                record = json.loads(path.with_suffix(".json").read_bytes())
                if (record["task"], record["role"], record["split"]) != (group, role, split):
                    raise ValueError("Wrong machine assignment")
            else:
                record = json.loads((path.parent / "manifest.json").read_bytes())[role]
            if record["sha256"] != digest(path):
                raise ValueError(f"Unverified frozen input {path}")
        datasets = plan.open(sources)
        return cls(datasets, device), datasets

    def __len__(self):
        return len(self.rows)

    def weights(self, mixture):
        types = [family(e.task) for e in self.rows]
        counts = Counter(types)
        if (
            not np.isclose(sum(mixture.values()), 1)
            or min(mixture.values()) <= 0
            or set(mixture) != set(counts)
        ):
            raise ValueError("Invalid supervised mixture")
        return torch.tensor(
            [len(self) * mixture[k] / counts[k] for k in types],
            device=self.device,
            dtype=torch.float32,
        )

    def epoch(self, seed, batch):
        """Pack whole microbatches into updates near the target number of examples."""
        if batch < 1:
            raise ValueError("Bad batch size")
        parts = list(self.parts)
        random.Random(seed).shuffle(parts)
        stages, current = [], []
        count = 0
        for part in parts:
            if count and abs(count - batch) < abs(count + len(part) - batch):
                stages.append(current)
                current, count = [], 0
            current.append(part)
            count += len(part)
        if count < batch / 2 and stages:
            stages[-1].extend(current)
        else:
            stages.append(current)
        return stages

    def rehearse(self, seed, training, fraction):
        """Draw whole science batches proportional to the rolling row budget."""
        if not 0 <= fraction <= 1:
            raise ValueError("Bad rehearsal rate")
        batches = [b for b in self.parts if b.science]
        if fraction and not batches:
            raise ValueError("No science prompts to rehearse")
        r = random.Random(seed)
        allocated = 0.0
        pool = []
        plan = []
        for group in training:
            allocated += sum(len(b) for b in group) * fraction
            sample = []
            while allocated > 0:
                if not pool:
                    pool = list(batches)
                    r.shuffle(pool)
                sample.append(pool.pop())
                allocated -= len(sample[-1])
            plan.append(sample)
        return plan

    @torch.no_grad()
    def predict(self, decoder, *, mode="model"):
        scores = torch.empty((len(self), len(ACTIONS)), device=self.device)
        other = torch.empty(len(self), device=self.device)
        for part in self.parts:
            batch = part.source.read(self.device)
            if mode == "model":
                a, z = decoder(batch)
            elif mode == "head":
                a, z = decoder.logits(batch["reference"])
            elif mode == "base":
                from .adapter import cap

                full = cap(decoder.projection(batch["reference"]).float(), decoder.softcap)
                a = full.index_select(-1, decoder.tokens)
                z = full.index_fill(-1, decoder.tokens, -torch.inf).logsumexp(-1)
            else:
                raise ValueError("Unknown prediction mode")
            scores[part.ids] = a
            other[part.ids] = z
        return scores, other

    @torch.no_grad()
    def snapshot(self, decoder, temperature):
        scores, _ = self.predict(decoder)
        return probabilities(scores, self.allowed, temperature)


def validate_mixture(train, validation, play, test=None):
    check_disjoint(train, validation, play)
    if {e.task for e in play.rows} != set(MACHINES):
        raise ValueError("Self-play requires all three kinds of design")
    if any(e.split != "train" for e in train.rows + play.rows) or any(
        e.split != "validation" for e in validation.rows
    ):
        raise ValueError("Unexpected data partition")
    if {e.details for e in train.rows if e.task == "drive"} & {
        e.details for e in play.rows if e.task == "drive"
    }:
        raise ValueError("Repeated moving brief")
    if test is not None:
        before = train.rows + validation.rows + play.rows
        if (
            any(e.split != "test" for e in test.rows)
            or {e.id for e in test.rows} & {e.id for e in before}
            or {e.group for e in test.rows} & {e.group for e in before}
        ):
            raise ValueError("Test group or observation used earlier")
