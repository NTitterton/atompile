"""Propose a legal repair with the centered GPT-OSS-120B players."""

from __future__ import annotations

import torch

from atompile import centered_designer as api
from nanollm.posttrain import backbone

from . import repair_order as p

r, fit, enc = p.r, p.fit, p.enc
old = enc.old


def context(request, bank, position=None):
    """Recover the exact last-layer group, including padding for a partial last block."""
    api.observed(request)
    if position is None:
        return [request["prompt"]], 0, 1
    turn, index = position
    if (
        type(turn) is not int
        or turn not in api.games.ROUND
        or type(index) is not int
        or index not in range(api.games.NEW[turn])
    ):
        raise ValueError("Invalid model position")
    rows = bank[api.games.ROUND[turn]]
    batch = api.order.MICRO
    group, offset = divmod(index, batch)
    if len(rows) != api.games.NEW[turn] or rows[index] != request or batch % old.MICRO:
        raise ValueError("Different batch or question")
    return (
        [api.observed(q)["prompt"] for q in rows[group * batch : (group + 1) * batch]],
        offset,
        old.MICRO,
    )


@torch.no_grad()
def single(
    net,
    codec,
    states,
    position,
    request,
    policy,
    seed,
    load,
    check,
    coefficients,
    *,
    eligible=api.ALL,
):
    if type(position) is not int or not 0 <= position < len(states):
        raise ValueError("Outside final layer batch")
    torch.manual_seed(r.SEEDS[0])
    player = r.Player(net, codec)
    values = {}
    for key in api.required(policy, seed):
        check(force=True)
        if key != "base":
            arm, s = key.split("-")
            player.use(load(int(s), arm))
        z, _ = fit.score(net, player, states, check)
        if z.shape != (len(states), 72) or z.dtype != torch.float32:
            raise ValueError("Expected 72 raw answers per request")
        row = z[position]
        if key != "base":
            row = row[64:] if key in api.c.old.TESTERS else row[:64]
        values[key] = row.tolist()
    return api.describe(request, policy, seed, values, coefficients, eligible=eligible)


def predict(
    request, policy, seed, folder, ck, *, position=None, eligible=api.ALL, sha256=None, guard=False
):
    from . import centered_package as pkg

    api.required(policy, seed)
    api.available(eligible)
    stamp = pkg.verify(folder, sha256)
    bank = fit.read(folder / "questions.json")
    coefficients = fit.read(folder / "prior.json")["weights"]["neighbors"]
    prompts, j, micro = context(request, bank, position)
    codec, tok = old.common.encoder(ck)
    group = old.tokenize(prompts, codec, exhaustive=True)
    if position is not None:
        group = p.pad(group, prompts)
    prefix = fit.read(folder / "training.json")["run"]["prefix_plan"]
    if (
        tok != prefix["tokenizer"]
        or codec.revision != prefix["revision"]
        or any(
            group.description[k] != prefix["tokens"][k]
            for k in ("offsets", "suffix", "width", "vocabulary")
        )
    ):
        raise ValueError("Changed GPT-OSS spelling or markers")

    def load(s, role):
        return fit.fit.reader(pkg.weights(folder, s, role))

    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        hidden = p.cache.prefill(net, group.ids, check, batch=micro)
        old.prefix.validate(hidden, len(group.ids))
        states = fit.States(hidden.cuda(), group.lengths.cuda())
        out = single(
            net,
            codec,
            states,
            j,
            request,
            policy,
            seed,
            load,
            check,
            coefficients,
            eligible=eligible,
        )
    return dict(
        model=stamp["sha256"],
        position=position,
        batch=len(group.ids),
        microbatch=micro,
        inputs=group.description["inputs"],
        **out,
    )
