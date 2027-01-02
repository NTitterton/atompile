"""Compute new design choices, inspect an opening, or reproduce a public batch."""

from __future__ import annotations

import torch

from atompile import context_release as layout

from . import brake_duel as previous
from . import outer_pairs as enc

api, p = layout.api, layout.p
players, run = previous.players, previous.run


def pack(folder, codec, drawing, i, view):
    rows = layout.drawings(folder)
    cfg = layout.read(folder / "rules-outer-pairs.json")
    if drawing is None:
        j, block, ix = api.group(i)
        drafts = rows["test"][p.sections("test")[j]][block]
        if drafts[ix] != rows["test"][i]:
            raise ValueError("Reordered test question")
    else:
        if i is not None:
            raise ValueError("Use an index or supply a fresh question")
        drafts = api.original.padding(drawing, rows["train"])
        ix = 0
    return drafts, ix, enc.batch(codec, drafts, cfg, view, exhaustive=True)


def predict(
    folder,
    ck,
    *,
    drawing=None,
    i=None,
    policy="league",
    view="visible",
    seed=None,
    role="designer",
    sha256=None,
    guard=False,
):
    """Only the designer has a recorded score on the new questions."""
    from . import context_package as pkg

    names = api.required(policy, seed, role)
    stamp = pkg.verify(folder, sha256)
    team = layout.snapshots(folder)
    files = layout.selected(layout.paths(folder, team), view)
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != team[view]["plan"]["tokenizer"] or codec.revision != p.REVISION:
        raise ValueError("Wrong tokenizer")
    rows, ix, tokens = pack(folder, codec, drawing, i, view)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        logits = previous.forward(net, player, names, files, check, tokens)
    answer = api.choose(
        rows[ix], policy, seed, {k: v[ix] for k, v in logits.items()}, role, view=view
    )
    identifier = None
    if drawing is None:
        j, block, _ = api.group(i)
        old = layout.scores(folder, view, j)
        if any(
            values.tobytes() != old[name][block].tobytes()
            for name, values in logits.items()
            if name in old
        ):
            raise ValueError("Saved and live scores differ")
        if role == "designer":
            api.check(answer, layout.read(folder / "outer-choices.json"), i)
        identifier = api.m.ident("test", i)
    return dict(
        model=stamp["sha256"],
        id=identifier,
        contexts=len(rows),
        players=list(names),
        filed_designer=drawing is None and role == "designer" and policy != "base" and seed is None,
        **answer,
    )
