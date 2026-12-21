"""Cache prompts for decoder training or verify actual attention gradients on the winner."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from atompile.fetch import GB, atomic_json, digest
from nanollm.posttrain.adapter import cross_entropy, targets
from nanollm.posttrain.boundaries import parity, prepare
from nanollm.posttrain.continuation import GROUPS, Plan, options
from nanollm.posttrain.text import Encoding


def inspect(plan, decoder, datasets):
    records = parity(decoder, datasets)
    print("Boundary parity", max(x["relative_error"] for x in records), flush=True)
    samples = []
    for dataset in datasets:
        # Never differentiate a held-out loss to check training.
        if dataset.rows[0].split != "train":
            continue
        for i in sorted({0, len(dataset.batches) // 2, len(dataset.batches) - 1}):
            b = dataset.batches[i]
            decoder.zero_grad(set_to_none=True)
            allowed, answer = targets([dataset.rows[j] for j in b.indexes], "cuda")
            example = b.read("cuda")
            torch.cuda.synchronize()
            start = time.monotonic()
            logits, other = decoder(example)
            loss = cross_entropy(logits, other, allowed, answer, 0.15).mean()
            loss.backward()
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
            grads = {k: float(m.B.grad.norm()) for k, m in decoder.adapters.items()}
            if not all(0 < g < float("inf") for g in grads.values()):
                raise ValueError(f"Missing attention gradients {grads}")
            norm = float(
                torch.nn.utils.clip_grad_norm_(decoder.trained(), 1, error_if_nonfinite=True)
            )
            samples.append(
                dict(
                    source=dataset.signature["manifest_sha256"],
                    batch=i,
                    examples=len(b.indexes),
                    tokens=b.tokens,
                    seconds=seconds,
                    loss=float(loss.detach()),
                    norm=norm,
                    gradients=grads,
                )
            )
            print(f"Gradient check {i}, {norm:.4g}, {b.tokens / seconds:.0f} tokens/s", flush=True)
    if not samples:
        raise ValueError("Include a training split for the gradient check")
    report = dict(
        name=plan.name,
        parameters=sum(p.numel() for p in decoder.trained()),
        origin_sha256=digest(plan.origin),
        parity=records,
        samples=samples,
        peak_gb=torch.cuda.max_memory_allocated() / GB,
    )
    atomic_json(Path("reports") / f"decoder-{plan.name}.json", report)
    print(report["parameters"], "trainable parameters", report["peak_gb"], "GB peak")


def main(args):
    plan = Plan.make(args)
    if "test" in args.roles and not (plan.root() / "locked.json").exists():
        raise ValueError("Lock the final policy before using the test files")
    if args.reserve_gb < 0:
        raise ValueError("Negative reserve")
    sources = plan.sources(args.roles, args.groups)
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Empty or repeated requests")
    for source, _ in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    codec = Encoding(plan.name)
    model = plan.load()
    for source, _ in sources:
        prepare(
            model,
            plan.spec.depth,
            plan.budget,
            source,
            args.cache,
            reserve=args.reserve_gb * GB,
            codec=codec,
        )
    datasets = plan.open(sources)
    print(sum(len(s.rows) for s in datasets), "prompt states ready", flush=True)
    if args.inspect:
        decoder = plan.decoder(model, datasets)
        inspect(plan, decoder, datasets)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument(
        "--roles",
        nargs="+",
        choices=("train", "validation", "play", "test"),
        default=["train", "validation", "play"],
    )
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--reserve-gb", type=int, default=900)
    p.add_argument("--inspect", action="store_true")
    main(p.parse_args())
