"""Select the locked winner, input sources and checkpoint for decoder adaptation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from atompile.fetch import digest

from .adapter import Readout
from .backbone import load
from .boundaries import Dataset, compact
from .decoder import LoRAConfig
from .text import MODELS

MACHINES = ("gear", "bearing", "drive")
GROUPS = ("science", "extra", *MACHINES)
ROLES = ("train", "validation", "play", "test")


def paths(data, groups, roles):
    for role in roles:
        for group in groups:
            if group not in GROUPS or role not in ROLES:
                raise ValueError("Unknown prompt group or role")
            if role == "play" and group not in MACHINES or role == "test" and group == "science":
                continue
            yield data / group / f"{role}.parquet", "train" if role == "play" else role


def select_origin(comparison, trial):
    """Resolve a training seed only from the matching supervised run."""
    data = json.loads(comparison.read_bytes())
    name = data["winner"]
    records = data["models"]
    if set(records) != set(MODELS) or name != min(
        MODELS, key=lambda key: (-records[key]["mean"], records[key]["forward_seconds"])
    ):
        raise ValueError("Invalid comparison winner")
    for model, summary in records.items():
        source = trial / "sft" / model / "result.json"
        report = json.loads(source.read_bytes())
        observed = [
            dict(seed=s["seed"], epoch=s["epoch"], score=s["score"]) for s in report["seeds"]
        ]
        if (
            digest(source) != summary["result_sha256"]
            or report["phase"] != "sft"
            or report["recipe"]["model"] != model
            or report["recipe"]["trial"] != data["recipe"]
            or report["mean"] != summary["mean"]
            or summary["seeds"] != observed
        ):
            raise ValueError("Mismatched model selection artifacts")
        if model == name:
            chosen = max(report["seeds"], key=lambda s: s["score"])
            adapter = source.parent / str(chosen["seed"]) / "best.safetensors"
            if digest(adapter) != chosen["sha256"]:
                raise ValueError("Changed selection checkpoint")
    return name, adapter


def options(parser):
    for label, path in (
        ("config", "configs/continuation-valid.json"),
        ("comparison", "reports/comparison.json"),
        ("trial", "runs/trial"),
        ("data", ".local/trial"),
        ("features", "runs/features"),
        ("cache", "runs/boundaries"),
        ("output", "runs/continuation"),
    ):
        parser.add_argument("--" + label, type=Path, default=Path(path))


@dataclass(frozen=True)
class Plan:
    args: object
    settings: dict
    name: str
    origin: Path
    spec: LoRAConfig
    budget: int

    @classmethod
    def make(cls, args):
        settings = json.loads(args.config.read_bytes())
        name, adapter = select_origin(args.comparison, args.trial)
        cfg = dict(settings["decoder"][name])
        budget = cfg.pop("batch_tokens")
        if settings["version"] != "continuation-v1" or not 256 <= budget <= 16384:
            raise ValueError("Unexpected training plan")
        return cls(args, settings, name, adapter, LoRAConfig(**cfg), budget)

    def root(self):
        return self.args.output / self.name

    def sources(self, roles, groups=GROUPS):
        return list(paths(self.args.data, groups, roles))

    def open(self, sources):
        return [
            Dataset.read(self.args.cache, self.name, self.spec.depth, self.budget, path, role)
            for path, role in sources
        ]

    def load(self):
        torch.cuda.set_per_process_memory_fraction(0.80)
        return load(self.name)

    def decoder(self, model, datasets):
        # Use the global feature scale of the training mixture. It is folded into
        # the saved A factor, so the evaluation graph is independent of this scale.
        torch.manual_seed(self.settings["seed"])
        n = sum(len(d.rows) for d in datasets)
        rms2 = sum(len(d.rows) / d.scale**2 for d in datasets) / n
        head = Readout.load(self.args.features / self.name)
        return compact(model, self.spec, head, rms2**-0.5, self.origin)
