"""Diagnose Inkling's batch sensitivity before using the full frozen checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from atompile.fetch import atomic_json
from nanollm.posttrain.backbone import metadata
from nanollm.posttrain.encode import Encoder


def examine(model, tokens, n):
    handles = []
    diffs = []
    future = []

    def capture(key):
        def record(module, inputs, output):
            if key.endswith("attention"):
                assert output[1].shape[-2:] == (tokens.shape[1], tokens.shape[1])
                future.append(output[1].triu(1).abs().max())
            value = output[0] if isinstance(output, tuple) else output
            x, y = value[:, :n].float().chunk(2)
            diffs.append((key, (x - y).norm() / x.norm().clamp_min(1e-6)))

        return record

    for i, layer in enumerate(model.body.layers):
        for part, attr in (
            ("attention", "self_attn"),
            ("post_att", "post_attention_convolution"),
            ("moe", "mlp"),
            ("post_moe", "post_mlp_convolution"),
        ):
            handles.append(getattr(layer, attr).register_forward_hook(capture(f"{i}.{part}")))
    try:
        a, b = model.hidden(tokens)[:, :n].chunk(2)
    finally:
        for h in handles:
            h.remove()
    key = [(name, float(d)) for name, d in diffs if d != 0]
    la, lb = model.logits(a), model.logits(b)
    return dict(
        executions=len(future),
        future_max=float(torch.stack(future).max()),
        relative_state_error=float((a.float() - b.float()).norm() / a.float().norm()),
        first_difference=key[0] if key else None,
        same_top=float((la.argmax(-1) == lb.argmax(-1)).float().mean()),
        forward_kl=float(
            torch.nn.functional.kl_div(
                lb.log_softmax(-1), la.log_softmax(-1), log_target=True, reduction="sum"
            )
            / la.shape[0]
            / n
        ),
    )


def sensitivity(model, ids, n):
    x = model.body.embed_tokens(ids).detach().requires_grad_(True)
    states = model.body(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state
    # An arbitrary projection of one row's entire prefix. Check both future
    # positions of that row and every position of the independently batched row.
    prefix = states[0, :n].float()
    grad = torch.autograd.grad((prefix * torch.randn_like(prefix)).sum(), x)[0].float()
    return dict(
        earlier_max=float(grad[0, :n].abs().max()),
        future_max=float(grad[0, n:].abs().max()),
        other_row_max=float(grad[1:].abs().max()),
    )


def run(files):
    torch.manual_seed(617)
    torch.cuda.set_per_process_memory_fraction(0.8)
    encoder = Encoder("inkling", 6144, Path("runs/features"))
    encoder.start()
    model = encoder.model
    ids = torch.randint(50, 199000, (8, 32), device="cuda")
    data = {"revision": metadata("inkling")["revision"], "checks": []}
    for n in (10, 23):
        changed = ids.clone()
        changed[:, n:] = 17
        duplicated = examine(model, torch.cat([ids, ids]), n)
        paired = examine(model, torch.cat([ids, changed]), n)
        derivative = sensitivity(model, ids[:2], n)
        result = dict(prefix=n, duplicate=duplicated, changed=paired, gradient=derivative)
        data["checks"].append(result)
        print(result, flush=True)
        atomic_json(Path("reports/inkling-mask.json"), data)
        if (
            derivative["earlier_max"] <= 0
            or derivative["future_max"] != 0
            or derivative["other_row_max"] != 0
            or any(
                r["future_max"] != 0 or not 0 <= r["forward_kl"] < 0.01
                for r in (duplicated, paired)
            )
        ):
            raise ValueError("Inkling failed the attention or gradient test")
    torch.cuda.empty_cache()
    for path in files:
        encoder.encode(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encode", type=Path, nargs="+", default=[])
    run(p.parse_args().encode)
