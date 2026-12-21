"""Compute reusable language-model states. Only the prompt reaches the Transformer."""

import argparse
from pathlib import Path

import torch

from nanollm.posttrain.encode import Encoder
from nanollm.posttrain.text import MODELS

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=Path("runs/features"))
    p.add_argument("--batch-tokens", type=int, default=6144)
    p.add_argument("--block", type=int, default=512)
    args = p.parse_args()
    torch.manual_seed(617)
    torch.cuda.set_per_process_memory_fraction(0.80)
    encoder = Encoder(args.model, args.batch_tokens, args.output)
    for f in args.files:
        encoder.encode(f, block=args.block)
