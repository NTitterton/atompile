"""Allow an unchanged placement optimizer to learn from unloaded static contact scans."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from nanollm.gears import contact_fields as cf
from nanollm.gears import turn_arrays as ta

from . import coordinate_policy as original


@dataclass(frozen=True)
class Batch(original.Batch):
    field: torch.Tensor

    def __post_init__(self):
        super().__post_init__()
        if (
            self.field.shape != (len(self), ta.N, cf.WIDTH)
            or self.field.dtype != torch.float32
            or self.field.requires_grad
            or self.field.device.type != "cpu"
            or not torch.isfinite(self.field).all()
            or self.field.abs().max() > 2
        ):
            raise ValueError("Invalid contact features")

    @classmethod
    def read(cls, rows, hidden, mode, fields):
        if mode.get("physical") is not True or type(mode.get("centroid")) is not bool:
            raise ValueError("A physical placement and contact treatment are required")
        base = original.Batch.read(rows, hidden, mode)
        values = fields.batch([r["prompt"] for r in rows], centroid=mode["centroid"])
        return cls(base.context, base.moves, base.hidden, torch.from_numpy(values))


class Network(original.Network):
    """Initialize the extra projection at zero to share every baseline logit."""

    def __init__(self, cfg, name, seed):
        super().__init__(cfg, name, seed)
        with torch.random.fork_rng(devices=[]):
            self.field = nn.Linear(cf.WIDTH, cfg["model"]["width"], bias=False)
            nn.init.zeros_(self.field.weight)

    def forward(self, x, idx):
        h = self.common(x.context[idx])
        if self.state is not None:
            if x.hidden is None or self.scale.item() <= 0:
                raise ValueError("Missing state or fitted normalization")
            h = h + self.state((x.hidden[idx] - self.center) * self.scale)
        elif x.hidden is not None:
            raise ValueError("Unexpected prompt state")
        z = h[:, None, :] + self.candidate(x.moves[idx]) + self.field(x.field[idx])
        return self.score(z).squeeze(-1)
