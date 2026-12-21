"""Smoke test a full frozen checkpoint, including basic linguistic and causal checks."""

import argparse
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from atompile.fetch import atomic_json
from nanollm.posttrain.backbone import checkpoint, load, metadata

SENTENCES = [
    "The chemical symbol for carbon is C. The chemical symbol for hydrogen is H.",
    "A right angle is equal to ninety degrees. There are four right angles in a circle.",
    "The capital of France is Paris. The capital of Italy is Rome.",
    "One plus one equals two. Two plus two equals four. Three plus three equals six.",
]


@torch.no_grad()
def run(name, sizes, encoder=None):
    torch.manual_seed(812)
    torch.cuda.set_per_process_memory_fraction(0.80)
    total = time.monotonic()
    tokenizer = Tokenizer.from_file(str(checkpoint(name) / "tokenizer.json"))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    print("Loading", name, flush=True)
    if encoder is not None:
        encoder.start()
        model = encoder.model
    else:
        model = load(name)
    torch.cuda.synchronize()
    report = {
        "model": metadata(name)["model"],
        "revision": metadata(name)["revision"],
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "load_seconds": round(time.monotonic() - total, 2),
        "width": model.width,
        "resident_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
    }
    print(report, flush=True)
    texts = [encode(s) for s in SENTENCES]
    tokens = torch.tensor(
        [seq for x in texts for seq in (x + [0] * (32 - len(x)), x[::-1] + [0] * (32 - len(x)))],
        device="cuda",
    )
    mask = (
        torch.arange(31, device="cuda")[None, :]
        < torch.tensor([len(t) - 1 for t in texts for _ in range(2)], device="cuda")[:, None]
    )
    # Probe all 36 attention matrices of the packed checkpoint. At the
    # first discrepancy, distinguish attention from grouped expert arithmetic.
    traces = {}
    future = []
    handles = []

    def record(key):
        def observe(_layer, inputs, output):
            y = output[0] if isinstance(output, tuple) else output
            if key.endswith(".attention") and name == "gpt-oss":
                weights = output[1]
                future.append(weights.triu(1).abs().max())
            y = y.view(len(tokens), tokens.shape[1], -1)[:, :10].contiguous()
            traces.setdefault(key, []).append(y)

        return observe

    if name == "gpt-oss":
        for i, layer in enumerate(model.body.layers):
            for label, part in (("attention", layer.self_attn), ("mlp", layer.mlp)):
                handles.append(part.register_forward_hook(record(f"{i}.{label}")))
    hidden = model.hidden(tokens)
    logits = model.logits(hidden[:, :-1])
    losses = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), tokens[:, 1:], reduction="none"
    )
    values = (losses * mask).sum(1) / mask.sum(1)
    report.update(forward_nll=values[0::2].mean().item(), reversed_nll=values[1::2].mean().item())
    if not report["forward_nll"] < report["reversed_nll"] or not report["forward_nll"] < 7:
        raise ValueError(f"Poor next token results: {report}")
    t2 = tokens.clone()
    t2[:, 10:] = 17
    h2 = model.hidden(t2)
    for handle in handles:
        handle.remove()
    differences = {
        key: float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-12))
        for key, (a, b) in traces.items()
    }
    report["first_changed_module"] = next(
        (key for key, value in differences.items() if value), None
    )
    report["module_differences"] = differences
    if future:
        report["max_future_attention"] = float(torch.stack(future).max())
        if len(future) != 2 * len(model.body.layers) or report["max_future_attention"] != 0.0:
            raise ValueError("The attention calculation included future tokens")
    traces.clear()
    report["causal_relative_error"] = float(
        (hidden[:, :10] - h2[:, :10]).float().norm() / hidden[:, :10].float().norm()
    )
    # Compare suffix sensitivity with reductions that change batch shape
    # or routing order. An attention-mask defect and numeric sensitivity
    # require different follow-ups.
    prefix = logits[:, :10].float()

    def compare(states):
        other = model.logits(states[:, :10])
        return dict(
            state_error=float(
                (hidden[:, :10].float() - states[:, :10].float()).norm()
                / hidden[:, :10].float().norm()
            ),
            argmax_agreement=float((prefix.argmax(-1) == other.argmax(-1)).float().mean()),
            forward_kl=float(
                torch.nn.functional.kl_div(
                    other.log_softmax(-1), prefix.log_softmax(-1), log_target=True, reduction="sum"
                )
                / prefix.shape[0]
                / prefix.shape[1]
            ),
        )

    report["prefix_diagnostics"] = {
        "identical": compare(model.hidden(tokens)),
        "changed_suffix": compare(h2),
        "truncated": compare(model.hidden(tokens[:, :10].contiguous())),
        "batched_reversed": compare(model.hidden(tokens.flip(0)).flip(0)),
    }
    # Hold all kernel shapes, routing histograms and reductions fixed by
    # running the two different suffixes together. Prefix outputs should
    # then match even if cross-launch reductions are numerically different.
    a, b = model.hidden(torch.cat([tokens, t2]))[:, :10].chunk(2)
    report["same_batch_equal"] = bool(torch.equal(a, b))
    report["same_batch_error"] = float((a.float() - b.float()).norm() / a.float().norm())
    diag = report["prefix_diagnostics"]
    report["same_shape_repeatable"] = diag["identical"]["state_error"] == 0
    print(report, flush=True)
    atomic_json(Path("reports") / f"prefix-{name}.json", report)
    if not report["same_batch_equal"] or not report["same_shape_repeatable"]:
        raise ValueError("Identical prefixes differ with the same batch layout")
    if report["causal_relative_error"] > 0.05 and not (
        name == "gpt-oss"
        and str(report["first_changed_module"]).endswith(".mlp")
        and diag["changed_suffix"]["forward_kl"] < 0.01
        and report["max_future_attention"] == 0.0
    ):
        raise ValueError(f"Causal invariance check failed: {report['prefix_diagnostics']}")
    print(report, flush=True)
    speeds = []
    for size in sizes:
        ids = tokens[:1].repeat(size, 8)
        torch.cuda.synchronize()
        start = time.monotonic()
        states = model.hidden(ids)
        torch.cuda.synchronize()
        duration = time.monotonic() - start
        if not torch.isfinite(states).all():
            raise ValueError("Nonfinite model")
        speed = dict(
            tokens=ids.numel(),
            seconds=round(duration, 3),
            tokens_per_second=round(ids.numel() / duration, 1),
            peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
        )
        print(speed, flush=True)
        speeds.append(speed)
    report["batches"] = speeds
    atomic_json(Path("reports") / f"checkpoint-{name}.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["inkling", "gpt-oss"])
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 4, 12, 24])
    p.add_argument("--encode", type=Path, nargs="+")
    p.add_argument("--batch-tokens", type=int, default=6144)
    p.add_argument("--output", type=Path, default=Path("runs/features"))
    args = p.parse_args()
    if args.encode:
        from nanollm.posttrain.encode import Encoder

        encoder = Encoder(args.name, args.batch_tokens, args.output)
        run(args.name, args.sizes, encoder=encoder)
        torch.cuda.empty_cache()
        for file in args.encode:
            encoder.encode(file)
    else:
        run(args.name, args.sizes)
