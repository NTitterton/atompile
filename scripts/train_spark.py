"""Fit the two matched projection adapters or continue the selected one through self-play."""

import argparse
from pathlib import Path

import torch

from nanollm.posttrain.briefs import CONFIG
from nanollm.posttrain.text import MODELS
from nanollm.posttrain.trial import select, train

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["sft", "select", "rl"])
    p.add_argument("model", nargs="?", choices=MODELS)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--features", type=Path, default=Path("runs/features"))
    p.add_argument("--data", type=Path, default=Path(".local/trial"))
    p.add_argument("--output", type=Path, default=Path("runs/trial"))
    p.add_argument("--origin", type=Path)
    p.add_argument("--report", type=Path, default=Path("reports/comparison.json"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--extra-train", nargs="*", type=Path, default=[])
    p.add_argument("--extra-play", nargs="*", type=Path, default=[])
    args = p.parse_args()
    if args.phase == "select":
        print(select(args.output, args.report))
    else:
        if not args.model:
            p.error("Choose the checkpoint")
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.25)
        train(args)
