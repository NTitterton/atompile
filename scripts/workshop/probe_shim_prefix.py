"""Locate effects of batch size in the first eight Shims test prompts.

Compare the same eight prefixes batched, row-reversed, with replaced future
tokens, or as single requests. Separately change the other seven prompts.
The direct comparison resets the single-row calculation at each block.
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

REPORT = Path("reports/shim-prefix.json")
REFERENCE = Path("reports/shim-batches.json")
PIN = "317b46ead886cc386ed31c60e2684a9aeda36e73183fb843d92ed056e77ecf9f"


def predict_inputs(tokens):
    ids = tokens.ids
    lens = tokens.lengths[:8]
    if (
        ids.ndim != 2
        or len(ids) < 16
        or lens.shape != (8,)
        or not ((lens > 0) & (lens < ids.shape[1])).all()
    ):
        raise ValueError("Need two complete batches with right padding")
    group = ids[:8].contiguous()
    alt = group.clone()
    alt[torch.arange(alt.shape[1])[None, :] >= lens[:, None]] = tokens.description["vocabulary"][0]
    return dict(
        group=group,
        single=group,
        reverse=group.flip(0),
        future=alt,
        neighbors=torch.cat((group[:1], ids[8:15])),
        identical=group[:1].repeat(8, 1),
    )


def capture(net, block, x):
    """Capture the residual after attention and the expert choices passed to grouped MM."""
    state = {}

    def residual(layer, args):
        state["attention"] = args[0]

    def routes(layer, args):
        hidden, ids, weights = args
        if (
            hidden.shape != x.flatten(0, 1).shape
            or ids.shape != weights.shape
            or ids.shape[0] != len(hidden)
        ):
            raise ValueError("Changed expert interface")
        state["routes"] = ids.view(*x.shape[:2], -1)
        state["weights"] = weights.view(*x.shape[:2], -1)

    a = block.post_attention_layernorm.register_forward_pre_hook(residual)
    b = block.mlp.experts.register_forward_pre_hook(routes)
    try:
        state["out"] = stream.block(net, block, x)
    finally:
        a.remove()
        b.remove()
    if set(state) != {"attention", "routes", "weights", "out"}:
        raise ValueError("Missing decoder observations")
    return state


def singles(net, block, x, check):
    rows = []
    for v in x.split(1):
        check()
        rows.append(capture(net, block, v))
    return {k: torch.cat([a[k] for a in rows]) for k in rows[0]}


def compare(a, b, lengths):
    """Count changed *real token positions*. The right padding never contributes."""
    n, m = a["out"].shape[:2]
    if lengths.shape != (n,) or not ((lengths > 0) & (lengths <= m)).all():
        raise ValueError("Invalid real lengths")
    valid = torch.arange(m, device=lengths.device)[None, :] < lengths[:, None]
    if set(a) != set(b) or any(a[k].shape != b[k].shape or a[k].shape[:2] != (n, m) for k in a):
        raise ValueError("Unmatched arrays")
    info = {}
    for key in ("attention", "out", "weights"):
        delta = (a[key].float() - b[key].float()).abs().amax(2)
        if not delta.isfinite().all():
            raise ValueError("Nonfinite comparison")
        info[key] = int(((delta != 0) & valid).sum())
        info[key + "_max"] = float(delta.masked_fill(~valid, 0).max())
    i, j = a["routes"], b["routes"]
    order = (i != j).any(-1)
    changed = (i.sort(-1).values != j.sort(-1).values).any(-1)
    info.update(
        ordered_routes=int((order & valid).sum()),
        expert_sets=int((changed & valid).sum()),
        last_queries=int(
            (
                (a["out"] != b["out"]).any(-1)[torch.arange(n, device=lengths.device), lengths - 1]
            ).sum()
        ),
    )
    return info


def trace(net, tokens, check):
    ids = predict_inputs(tokens)
    keys = list(ids)
    embeddings = cache.embed(net, torch.cat(list(ids.values())))
    live = {k: v.cuda() for k, v in zip(keys, embeddings.split(8), strict=True)}
    lengths = tokens.lengths[:8].cuda()
    answer = []
    for i in range(35):
        check(force=True)
        layer = net.layer(i)
        ref = capture(net, layer, live["group"])
        direct = singles(net, layer, live["group"], check)
        log = {"block": i + 1, "direct": compare(ref, direct, lengths)}
        first = {k: v[:1] for k, v in ref.items()}
        for key in keys[1:]:
            check()
            candidate = (
                singles(net, layer, live[key], check)
                if key == "single"
                else capture(net, layer, live[key])
            )
            live[key] = candidate["out"]
            if key == "reverse":
                candidate = {k: v.flip(0) for k, v in candidate.items()}
            if key in ("identical", "neighbors"):
                log[key] = compare(first, {k: v[:1] for k, v in candidate.items()}, lengths[:1])
            else:
                log[key] = compare(ref, candidate, lengths)
        answer.append(log)
        live["group"] = ref["out"]
        if i in (0, 1, 7, 15, 23, 31, 34):
            print(
                "block",
                i + 1,
                "direct",
                log["direct"]["out"],
                "single",
                log["single"]["out"],
                "reversed",
                log["reverse"]["out"],
                "future",
                log["future"]["out"],
                flush=True,
            )
        del ref, layer, candidate, direct, first
    return answer, live


def check_first(net, codec, tokens, live, reference, check):
    """Verify both the batch comparison's standalone frozen scores and its two action strings."""
    torch.manual_seed(fit.shims.settings()["fit"]["seeds"][0])
    model = fit.Player(net, codec)
    lengths = tokens.lengths[:8].cuda()
    scores = {}
    for key, path in (("group", "last"), ("single", "single")):
        check(force=True)
        values = torch.cat(
            [model(x, size) for x, size in zip(live[key].split(1), lengths.split(1), strict=True)]
        )
        if key == "single" and values[0].tolist() != reference["first"]["base"]:
            raise ValueError("Unmatched single-request base scores")
        letters = "".join(fit.shims.CODES[j] for j in values[:, :6].argmax(-1).tolist())
        if letters != reference["paths"][path]["policies"]["base"]["actions"][:8]:
            raise ValueError("Changed base choices")
        scores[path] = letters
    return scores


@torch.no_grad()
def run(ck, guard):
    if digest(REFERENCE) != PIN:
        raise ValueError("Different batch report")
    reference = json.loads(REFERENCE.read_bytes())
    cfg = fit.read(fit.shims.SEAL)["run"]
    codec, tokens, plan = prefix.inputs("test", ck)
    if (
        cfg["prefix"]["plan"] != plan
        or cfg["source"] != fit.source()
        or cfg["prefix"]["torch"] != str(torch.__version__)
        or cfg["prefix"]["cuda"] != torch.version.cuda
        or reference["prompts"] != plan["tokens"]["inputs"]
    ):
        raise ValueError("Use the original stack and batch inputs")
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        result, live = trace(net, tokens, check)
        base = check_first(net, codec, tokens, live, reference, check)
    return dict(
        reference=PIN,
        script=digest(Path(__file__)),
        prompts=reference["prompts"],
        lengths=tokens.lengths[:8].tolist(),
        blocks=result,
        base=base,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify != args.out.is_file() or args.out.is_symlink():
        p.error("Use a fresh file or --verify on a saved report")
    data = run(args.checkpoints, args.guard_service)
    if args.verify:
        if json.loads(args.out.read_bytes()) != data:
            raise ValueError("Changed prefix trace")
    else:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()
