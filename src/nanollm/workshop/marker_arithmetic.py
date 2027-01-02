"""Probe numerical differences in the frozen model while keeping the actual inputs intact."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from pathlib import Path

import torch

from atompile import marker_arithmetic as study
from atompile.fetch import digest

from . import branch_attention as branches
from . import separate_cuts as masked

p, d = study.p, study.d
CLI = Path("scripts/workshop/marker_arithmetic.py")


def source():
    from transformers.models.gpt_oss import modeling_gpt_oss as engine

    modules = (engine, masked, branches, study)
    return dict(
        code={m.__name__: digest(Path(m.__file__)) for m in modules},
        probe=digest(Path(__file__)),
        cli=digest(CLI),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        original=masked.source(),
    )


def aligned(x, order):
    """Move the recorded rows back only for analysis. Keep the leading and trailing rows."""
    b, n, c = x.shape
    if b != 2 * study.ROWS or n not in (p.COLS, p.WIDTH) or order.shape != (study.ROWS, p.COLS):
        raise ValueError("Wrong batch or marker count")
    halves = x.chunk(2)

    def parts(t):
        if n == p.COLS:
            return t[:, :0], t, t[:, :0]
        return t[:, : p.BASE], t[:, p.BASE : p.USED], t[:, p.USED :]

    left, right = map(parts, halves)
    reverse = order.argsort(1)
    tokens = right[1].reshape(study.ROWS, p.COLS, -1, c)
    compare = tokens[torch.arange(study.ROWS, device=x.device)[:, None], reverse].flatten(1, 2)
    return left, (right[0], compare, right[2])


def describe(x, order, router=False):
    if router:
        x = x.sort(dim=-1).values
    a, b = aligned(x, order)

    def count(i):
        return int((a[i] != b[i]).any(-1).sum().item())

    span = None
    if not router:
        span = float((a[1].float() - b[1].float()).abs().max().item())
    return dict(
        channels=x.shape[-1],
        tokens=count(1),
        prefix=count(0),
        pads=count(2),
        changed=int((a[1] != b[1]).sum().item()),
        maximum=span,
    )


def capture(layer, fn, count):
    """Observe actual module calls, including the mixture entering the output projection."""
    a = layer.self_attn
    seen = {}

    def save(k, value):
        if k in seen:
            raise ValueError("Observation used twice")
        seen[k] = value.detach()

    def observe(k):
        def hook(_, args, out):
            if k == "attention":
                save("mixture", args[0])
            if k == "experts":
                ids = out[2]
                out = ids.reshape(count, -1, ids.shape[-1])
            save(k, out)

        return hook

    with ExitStack() as stack:
        modules = dict(
            query=a.q_proj,
            key=a.k_proj,
            value=a.v_proj,
            attention=a.o_proj,
            experts=layer.mlp.router,
        )
        for k, m in modules.items():
            stack.callback(m.register_forward_hook(observe(k)).remove)
        out = fn()
        save("output", out)
    if set(seen) != set(study.STAGES) or out.shape[0] != count or not torch.isfinite(out).all():
        raise ValueError("Incomplete layer or nonfinite output")
    return seen


def one_layer(net, layer, step, hidden, order, check, index, pos=None):
    rows = []
    groups = masked.cache.microbatches(len(hidden), p.MICRO) if pos is None else [slice(None)]
    for group in groups:
        check()
        part = hidden[group]

        def apply(part=part):
            if pos is None:
                return step.block(net, layer, part)
            return step.suffix(layer, net.rotary, part, pos)

        rows.append(capture(layer, apply, len(part)))

    stages = {}
    result = torch.cat([batch["output"] for batch in rows], 0)
    for key in study.STAGES:
        value = result if key == "output" else torch.cat([batch.pop(key) for batch in rows], 0)
        stages[key] = describe(value, order, router=key == "experts")
    # Only the actual hidden states go to the next layer, in their original order.
    head = result[: study.ROWS].contiguous().view(torch.uint8).cpu()
    trace = dict(
        layer=index, stages=stages, first_half=hashlib.sha256(memoryview(head.numpy())).hexdigest()
    )
    return result, trace


def arrange(ids, order):
    if (
        ids.shape != (study.ROWS, p.WIDTH)
        or order.shape != (study.ROWS, p.COLS)
        or (
            not torch.equal(order.sort(dim=1).values, torch.arange(p.COLS).expand(study.ROWS, -1))
            or order.dtype != torch.long
        )
    ):
        raise ValueError("Need a whole-marker permutation per drawing")
    copy = ids.clone()
    tail = ids[:, p.BASE : p.USED].reshape(study.ROWS, p.COLS, p.STRIDE)
    copy[:, p.BASE : p.USED] = tail[torch.arange(study.ROWS)[:, None], order].flatten(1, 2)
    return torch.cat((ids, copy), 0)


@torch.no_grad()
def run(ck, guard):
    token, old = study.history()
    if token["source"] != masked.source():
        raise ValueError("Different original computation")
    codec, tokenizer = masked.common.encoder(ck)
    rows, _ = masked.training()
    i, z, note = next(masked.chunks(codec, tokenizer, rows, "train", "shuffled"))
    if i or note != token["groups"]["train"]["0"]:
        raise ValueError("Different training batch")
    initial = z.ids[: study.ROWS]
    orders = study.permutations()
    ids = {k: arrange(initial, torch.tensor(v)) for k, v in orders.items()}
    if not torch.equal(ids["masked"][study.ROWS :], masked.reverse_markers(initial)):
        raise ValueError("Control order changed")
    layouts = dict(masked=masked, compact=branches, permuted=branches)
    runs = {k: dict(order=v, layers=[]) for k, v in orders.items()}
    with masked.blocks.Guard(
        mib=masked.run.fit.CAP_MIB, reserve=masked.run.fit.RESERVE, local=guard
    ) as check:
        net = masked.blocks.Weights(masked.backbone.checkpoint("gpt-oss", ck))
        check(force=True)
        active = {k: masked.cache.embed(net, x).cuda() for k, x in ids.items()}
        maps = {k: torch.tensor(v, device="cuda") for k, v in orders.items()}
        for index in range(study.LAYERS - 1):
            check(force=True)
            layer = net.layer(index)
            for k, module in layouts.items():
                states, detail = one_layer(net, layer, module, active[k], maps[k], check, index)
                runs[k]["layers"].append(detail)
                active[k] = states
            del layer
            print(
                index,
                *(runs[k]["layers"][-1]["stages"]["output"]["tokens"] for k in layouts),
                flush=True,
            )
        check(force=True)
        torch.manual_seed(p.SEEDS[0])
        player = masked.Player(net, codec)
        pos = z.lengths[: 2 * study.ROWS].cuda()
        for k, module in layouts.items():
            runs[k]["prefix"] = masked.common.raw_digest(active[k].cpu())
            y, detail = one_layer(
                net, player.layer, module, active[k], maps[k], check, study.LAYERS - 1, pos=pos
            )
            runs[k]["layers"].append(detail)
            runs[k]["scores"] = player.score(y)[:, :, 6:8].cpu().tolist()
        check(force=True)
    result = dict(
        version=study.VERSION,
        protocol=study.PIN,
        revision=p.REVISION,
        source=source(),
        runs=runs,
        analysis=study.summarize(runs, old),
    )
    study.check(result)
    return result
