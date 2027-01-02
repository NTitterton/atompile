"""Score each complete cut and opening pair independently on GPT-OSS-120B."""

from __future__ import annotations

import torch

from atompile import separate_release as layout

from . import paired_queries as engine
from . import permutation_duel as prior
from . import separate_cuts as enc

api, p = layout.api, layout.p
run, players = prior.run, prior.players


def pack(folder, codec, drawing, i, view="shuffled"):
    """Keep the original sixteen-row batch and all non-marker tokens."""
    api.group(0 if drawing is not None else i, view)
    template = "shuffled" if view == "reversed" else view
    rows, ix, batch = prior.pack(folder, codec, drawing, i, template)
    index = 0 if i is None else i - ix
    maps = layout.r.orders("test", view)[index : index + len(rows)]
    spec = layout.read(folder / "rules-brake-players.json")["encoding"]
    digits = batch.description["vocabulary"][6:8]
    if view == "reversed":
        ids = enc.reverse_markers(batch.ids)
        texts = [
            enc.original.encode(codec, q, spec, pair, digits, True)[0]
            for q, pair in zip(rows, maps, strict=True)
        ]
        desc = {
            **batch.description,
            "inputs": enc.enc.mark(ids.numpy()),
            "prompts": layout.d.stamp(texts),
        }
        batch = enc.prefix.Inputs(ids, batch.lengths, desc)
    enc.isolate(codec, spec, rows, maps, batch.ids, digits)
    if (
        batch.ids.shape != (p.GROUP, p.WIDTH)
        or batch.lengths.tolist() != [layout.r.layout()["targets"]] * p.GROUP
    ):
        raise ValueError("Changed query width, batch or marker positions")
    return rows, ix, batch


@torch.no_grad()
def forward(net, player, names, files, check, tokens):
    states, _ = hidden(net, tokens, check)
    return {k: score(k, files, player, states, check) for k in names}


def hidden(net, tokens, check, plan=None):
    if plan is None:
        plan = dict(mode="live", microbatch=p.MICRO)
    x, note = enc.extract(net, tokens, plan, check)
    return run.fit.States(x.cuda(), tokens.lengths.cuda()), note


def score(name, files, player, states, check):
    check(force=True)
    if name == "base":
        players.shared.zero(player)
    else:
        role, path, pin = files[name]
        if not name.startswith(role + "-"):
            raise ValueError("Different role")
        run.prior.restore(path, pin, player)
    return engine.final(player, states, check, False)


def predict(
    folder,
    ck,
    *,
    drawing=None,
    i=None,
    policy="league",
    seed=None,
    view="shuffled",
    role="designer",
    sha256=None,
    guard=False,
):
    """Reproduce any test decision or apply its policy to a custom gear."""
    from . import separate_package as pkg

    names = api.required(policy, seed, role)
    stamp = pkg.verify(folder, sha256)
    team = layout.snapshots(folder)
    files = layout.paths(folder, team)
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != team["plan"]["tokenizer"] or codec.revision != p.REVISION:
        raise ValueError("Wrong tokenizer")
    rows, ix, tokens = pack(folder, codec, drawing, i, view)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = enc.Player(net, codec)
        logits = forward(net, player, names, files, check, tokens)
    answer = api.choose(
        rows[ix],
        policy,
        seed,
        {k: v[ix] for k, v in logits.items()},
        role,
        view=view,
        i=i if i is not None else 0,
    )
    identifier = None
    if drawing is None:
        j, block, _ = api.group(i, view)
        old = layout.scores(folder, j)
        if any(values.tobytes() != old[name][block].tobytes() for name, values in logits.items()):
            raise ValueError("Saved and live scores differ")
        api.check(answer, layout.read(folder / "separate-choices.json"), i)
        identifier = api.m.ident("test", i)
    return dict(
        model=stamp["sha256"],
        id=identifier,
        contexts=len(rows),
        players=list(names),
        filed=drawing is None and seed is None,
        **answer,
    )
