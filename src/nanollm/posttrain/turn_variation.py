"""Separate the dominant prompt direction from the remaining variability during training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import turn_policy as policy


@dataclass(frozen=True)
class Projection:
    unit: torch.Tensor
    ratio: float
    mean_share: float

    @classmethod
    def fit(cls, x):
        h = x.hidden.double()
        mean = h.mean(0)
        u = mean / mean.norm()
        power = h.square().sum()
        parallel = (h @ u).square().sum()
        ratio = float((power - parallel) / parallel)
        if not 0 < ratio < 1 or not torch.isfinite(u).all():
            raise ValueError("Expected a dominant non-degenerate mean direction")
        return cls(u, ratio, float(mean.square().sum() * len(h) / power))

    def map(self, h, power):
        """Apply the same symmetric linear operator to hidden rows or to rows of LoRA A."""
        if power not in (0, 0.5, 1) or h.ndim != 2 or h.shape[1] != len(self.unit):
            raise ValueError("Unexpected input or strength")
        if not power:
            return h
        v = h.double()
        return (v + (self.ratio**power - 1) * (v @ self.unit)[:, None] * self.unit).to(h.dtype)

    def inputs(self, x, power):
        if not power:
            return x
        return policy.Inputs(self.map(x.hidden, power), x.native, x.other_log_z, x.max_other)

    def share(self, x):
        h = x.hidden.double()
        return float((h @ self.unit).square().sum() / h.square().sum())

    @torch.no_grad()
    def fold(self, network, power):
        """Equivalent inference-time update operating directly on the base hidden state."""
        matrices = network.matrices()
        return dict(A=self.map(matrices["A"], power), B=matrices["B"])


class Priority(policy.Outcomes):
    """Take an all-pass action when available. Distinguish a zero-work pass from a failure."""

    def __init__(self, delivery, passed):
        super().__init__(delivery)
        if (
            passed.shape != self.delivery.shape
            or passed.dtype != np.bool_
            or np.any(delivery[~passed] != 0)
        ):
            raise ValueError("Invalid pass matrix")
        self.perfect = torch.tensor(passed.all(-1), dtype=torch.float32)
        self.utility = self.utility + self.perfect

    def match(self, ids, left, right):
        regular = super().match(ids, left, right)
        flags = self.perfect[ids]
        priority = flags.gather(1, left) - flags.gather(1, right)
        return torch.where(priority == 0, regular, priority)


def constants(game, passed):
    """Baseline from the entire supervision set, with first-code ties."""
    return dict(
        training_mean=int(np.argmax(game.delivery.mean((0, 2)))),
        training_pass=int(np.argmax(passed.all(-1).sum(0))),
        training_utility=int(np.argmax(policy.ta.utility(game.delivery).mean(0))),
    )
