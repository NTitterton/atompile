"""Run one two-cut game with a frozen prefix and individual designer and inspector LoRAs."""

from __future__ import annotations

import torch

from atompile import brake_release as layout

from . import brake_players as players

api, p = layout.api, layout.p
run, enc = players.run, players.enc


def pack(folder, codec, drawing, split, i):
    rows = layout.drawings(folder)
    spec = layout.read(folder / "rules-brake-players.json")
    if drawing is None:
        j, local, ix = api.group(split, i)
        drafts = rows[split][p.sections(split)[j]][local]
        position = p.sections(split)[j].start + local.start
        if position + ix != i or drafts[ix] != rows[split][i]:
            raise ValueError("Unexpected prompt order")
    else:
        if split is not None or i is not None:
            raise ValueError("Choose either a fresh or a recorded drawing")
        drafts = api.padding(drawing, rows["train"])
        ix = 0
    return drafts, ix, enc.batch(codec, drafts, spec, exhaustive=True)


@torch.no_grad()
def forward(net, player, names, files, check, tokens):
    n = len(tokens.ids)
    if n not in (p.GROUP, p.REPEAT % p.GROUP):
        raise ValueError("Changed inference batch")
    hidden = run.cache.prefill(net, tokens.ids, check, batch=p.MICRO)
    enc.prefix.validate(hidden, n)
    states = run.fit.States(hidden.cuda(), tokens.lengths.cuda())
    out = {}
    for name in names:
        check(force=True)
        if name == "base":
            players.shared.zero(player)
        else:
            role, path, pin = files[name]
            if not name.startswith(role + "-"):
                raise ValueError("Wrong player")
            run.prior.restore(path, pin, player)
        values = player(*states.take(slice(0, n)))
        if (
            values.shape != (n, 32)
            or values.dtype != torch.float32
            or not torch.isfinite(values).all()
        ):
            raise ValueError("Invalid digit scores")
        out[name] = values.contiguous().cpu().numpy()
    return out


def predict(
    folder,
    ck,
    *,
    drawing=None,
    split=None,
    i=None,
    policy="league",
    seed=None,
    sha256=None,
    guard=False,
):
    """A custom request has no stored scores and receives no physical grade."""
    from . import brake_package as pkg

    names = api.required(policy, seed)
    stamp = pkg.verify(folder, sha256)
    training = layout.read(folder / "brake-fit.json")
    files = layout.paths(folder, training)
    codec, tok = enc.common.encoder(ck)
    if tok != training["plan"]["tokenizer"] or codec.revision != p.REVISION:
        raise ValueError("Wrong tokenizer")
    rows, ix, tokens = pack(folder, codec, drawing, split, i)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        values = forward(net, player, names, files, check, tokens)
    decision = api.choose(rows[ix], policy, seed, {k: x[ix] for k, x in values.items()})
    identifier = None
    if drawing is None:
        j, batch, _ = api.group(split, i)
        stored = layout.scores(folder, split, j)
        if any(x.tobytes() != stored[k][batch].tobytes() for k, x in values.items()):
            raise ValueError("Saved and live scores differ on this runtime")
        api.check(decision, layout.read(folder / "brake-players.json"), split, i)
        identifier = api.m.prompt.ident(split, i)
    return dict(
        model=stamp["sha256"], id=identifier, contexts=len(rows), players=list(names), **decision
    )
