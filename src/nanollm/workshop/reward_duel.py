"""Compute new design choices, inspect an opening, or reproduce a public batch."""

from __future__ import annotations

import torch

from atompile import reward_release as layout

from . import brake_duel as previous

api, p = layout.api, layout.p
players, run, enc = previous.players, previous.run, previous.enc


def pack(folder, codec, drawing, i):
    rows = layout.drawings(folder)
    cfg = layout.read(folder / "rules-brake-players.json")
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
    return drafts, ix, enc.batch(codec, drafts, cfg, exhaustive=True)


def predict(
    folder,
    ck,
    *,
    drawing=None,
    i=None,
    policy="fine_league",
    seed=None,
    role="designer",
    sha256=None,
    guard=False,
):
    """Only the designer has a recorded score on the new questions."""
    from . import reward_package as pkg

    names = api.required(policy, seed, role)
    stamp = pkg.verify(folder, sha256)
    team = layout.snapshots(folder)
    files = layout.paths(folder, team)
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != team[0]["plan"]["tokenizer"] or codec.revision != p.REVISION:
        raise ValueError("Wrong tokenizer")
    rows, ix, tokens = pack(folder, codec, drawing, i)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        logits = previous.forward(net, player, names, files, check, tokens)
    answer = api.choose(rows[ix], policy, seed, {k: v[ix] for k, v in logits.items()}, role)
    identifier = None
    if drawing is None:
        j, block, _ = api.group(i)
        old = layout.scores(folder, j)
        if any(
            values.tobytes() != old[name][block].tobytes()
            for name, values in logits.items()
            if name in old
        ):
            raise ValueError("Saved and live scores differ")
        if role == "designer":
            api.check(answer, layout.read(folder / "reward-choices.json"), i)
        identifier = api.m.ident("test", i)
    return dict(
        model=stamp["sha256"],
        id=identifier,
        contexts=len(rows),
        players=list(names),
        filed_designer=drawing is None and role == "designer" and policy != "base" and seed is None,
        **answer,
    )
