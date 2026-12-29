"""Exchange only masked tokens' expert assignments in the first Shims block.

This is a local arithmetic check on frozen features. No replacement enters
a real prediction. Never use a training target to fill the prompt buffer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.workshop import blocks, cache, stream
from nanollm.workshop import shim_fit as fit
from nanollm.workshop import shim_prefix as prefix

TRACE = Path("reports/shim-prefix.json")
PIN = "98c77ba8360acd979e4c60c1d44cd0635f712876c3815f86f7395bf97dcf0174"
REPORT = Path("reports/shim-dispatch.json")


def record(net, layer, x):
    captured = {}

    def start(m, args):
        captured["residual"] = args[0].flatten(0, 1)

    def expert(m, args, out):
        captured["inputs"] = args
        captured["output"] = out

    first = layer.post_attention_layernorm.register_forward_pre_hook(start)
    second = layer.mlp.experts.register_forward_hook(expert)
    try:
        out = stream.block(net, layer, x)
    finally:
        first.remove()
        second.remove()
    captured["block"] = out.flatten(0, 1)
    return captured


def discrepancy(a, b):
    if a.shape != b.shape or a.ndim != 2 or a.dtype != b.dtype:
        raise ValueError("Compare the same rows")
    x, y = a.double(), b.double()
    d = x - y
    if not torch.isfinite(d).all():
        raise ValueError("Nonfinite expert results")
    return dict(
        rows=int((d != 0).any(-1).sum()),
        entries=int((d != 0).sum()),
        max=float(d.abs().max()),
        relative=float(d.norm() / x.norm().clamp_min(1e-10)),
    )


def interventions(experts, a, b, valid):
    """A and B differ outside the prefix. Hold either the IDs or all other inputs fixed."""
    x, i, w = a["inputs"]
    y, j, v = b["inputs"]
    if (
        valid.ndim != 1
        or valid.dtype != torch.bool
        or not valid.any()
        or valid.all()
        or len(x) != len(valid)
        or not all(
            torch.equal(s[valid], t[valid])
            for s, t in ((a["residual"], b["residual"]), (x, y), (i, j), (w, v))
        )
    ):
        raise ValueError("Changed inputs at a matched token")
    residual = a["residual"][valid]
    original = a["output"][valid]
    alternate = b["output"][valid]
    values_only = experts(y, i, v)[valid]
    ids_only = experts(x, j, w)[valid]
    masked = experts(x[valid], i[valid], w[valid])
    masked_again = experts(y[valid], j[valid], v[valid])
    if not torch.equal(original + residual, a["block"][valid]) or not torch.equal(
        alternate + residual, b["block"][valid]
    ):
        raise ValueError("Unexpected route or skip connection")
    raw = dict(alternate=alternate, values_only=values_only, ids_only=ids_only, unpad=masked)
    return dict(
        kept=int(valid.sum()),
        outside=int((~valid).sum()),
        outside_ids_changed=int((i != j).any(-1).sum()),
        outside_values_changed=int((x != y).any(-1).sum()),
        raw={k: discrepancy(original, val) for k, val in raw.items()},
        block={k: discrepancy(original + residual, val + residual) for k, val in raw.items()},
        routing_matches_alternate=torch.equal(ids_only, alternate),
        values_match_original=torch.equal(values_only, original),
        unpadded_equal=torch.equal(masked, masked_again),
    )


@torch.no_grad()
def experiment(ck, guard):
    metadata = json.loads(TRACE.read_bytes())
    if digest(TRACE) != PIN:
        raise ValueError("Unrecognized Shims probe")
    _, tokens, plan = prefix.inputs("test", ck)
    if (
        plan["tokens"]["inputs"] != metadata["prompts"]
        or tokens.lengths[:8].tolist() != metadata["lengths"]
    ):
        raise ValueError("Different prefix inputs")
    expected = fit.read(fit.shims.SEAL)["run"]
    if (
        plan != expected["prefix"]["plan"]
        or fit.source() != expected["source"]
        or str(torch.__version__) != expected["prefix"]["torch"]
        or torch.version.cuda != expected["prefix"]["cuda"]
    ):
        raise ValueError("Different numerical stack")
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        layer = net.layer(0)
        ids = tokens.ids[:8]
        valid = torch.arange(ids.shape[1])[None, :] < tokens.lengths[:8, None]
        other = ids.clone()
        other[~valid] = plan["tokens"]["vocabulary"][0]
        group, future = cache.embed(net, torch.cat([ids, other])).cuda().split(8)
        check(force=True)
        a, b = (record(net, layer, x) for x in (group, future))
        answer = interventions(layer.mlp.experts, a, b, valid.flatten().cuda())
        check(force=True)
    if answer["block"]["alternate"]["rows"] != metadata["blocks"][0]["future"]["out"]:
        raise ValueError("Different first block response")
    return dict(source=digest(Path(__file__)), reference=PIN, **answer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path, default=REPORT)
    a = p.parse_args()
    if a.verify != a.out.is_file() or a.out.is_symlink():
        p.error("Write a fresh report or verify a saved one")
    d = experiment(a.checkpoints, a.guard_service)
    if a.verify:
        if json.loads(a.out.read_bytes()) != d:
            raise ValueError("Different first block results")
    else:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(d, f, allow_nan=False, indent=2)
            f.write("\n")
    print(a.out, digest(a.out))


if __name__ == "__main__":
    main()
