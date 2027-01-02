"""Compute new design choices, inspect an opening, or reproduce a public batch."""

from __future__ import annotations

import torch

from atompile import permutation_release as layout

from . import brake_duel as previous
from . import shuffled_cuts as enc

api, p = layout.api, layout.p
players, run = previous.players, previous.run


def pack(folder, codec, drawing, i, view="shuffled"):
    """A fresh request uses the same marker order as row zero of this view."""
    rows = layout.drawings(folder)
    spec = layout.read(folder / "rules-brake-players.json")
    maps = layout.r.orders("test", view)
    if drawing is None:
        j, block, ix = api.group(i, view)
        section = p.sections("test")[j % 2]
        drafts = rows["test"][section][block]
        selected = maps[section][block]
        if drafts[ix] != rows["test"][i] or selected[ix] != maps[i]:
            raise ValueError("Reordered test question")
    else:
        if i is not None:
            raise ValueError("Use an index or supply a fresh question")
        drafts = api.original.padding(drawing, rows["train"])
        ix = 0
        selected = maps[: len(drafts)]
    old = enc.enc.batch(codec, drafts, spec, exhaustive=True)
    digits = old.description["vocabulary"][6:8]
    items = [
        enc.encode(codec, q, spec["encoding"], pair, digits, True)
        for q, pair in zip(drafts, selected, strict=True)
    ]
    text, codes = zip(*items, strict=True)
    ids = torch.tensor(codes, dtype=torch.int64)
    marks = old.ids[:, p.BASE : p.USED].numpy().reshape(len(drafts), 16, p.STRIDE)
    expected = old.ids.clone()
    expected[:, p.BASE : p.USED] = torch.from_numpy(
        enc.ordered(marks, selected).reshape(len(drafts), -1)
    )
    if not torch.equal(expected, ids):
        raise ValueError("Unexpected permutation")
    description = {
        **old.description,
        "prompts": layout.d.stamp(text),
        "inputs": enc.enc.mark(ids.numpy()),
    }
    return drafts, ix, enc.prefix.Inputs(ids, old.lengths, description)


def predict(
    folder,
    ck,
    *,
    drawing=None,
    i=None,
    policy="mixed-league",
    seed=None,
    view="shuffled",
    role="designer",
    sha256=None,
    guard=False,
):
    """Reproduce any test decision or apply its policy to a custom gear."""
    from . import permutation_package as pkg

    names = api.required(policy, seed, role)
    stamp = pkg.verify(folder, sha256)
    team = layout.snapshots(folder)
    files = layout.paths(folder, team)
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != team[0]["plan"]["tokenizer"] or codec.revision != p.REVISION:
        raise ValueError("Wrong tokenizer")
    rows, ix, tokens = pack(folder, codec, drawing, i, view)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        logits = previous.forward(net, player, names, files, check, tokens)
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
        api.check(answer, layout.read(folder / "shuffled-choices.json"), i)
        identifier = api.m.ident("test", i)
    return dict(
        model=stamp["sha256"],
        id=identifier,
        contexts=len(rows),
        players=list(names),
        filed=drawing is None and seed is None,
        **answer,
    )
