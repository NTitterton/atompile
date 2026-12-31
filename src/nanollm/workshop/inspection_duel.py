"""Run a single indexed gear design and inspection using the released GPT-OSS adapters."""

from __future__ import annotations

import numpy as np
import torch

from atompile import inspection_release as layout

from . import inspection_players as players

api, p = layout.api, layout.p
run, enc = players.run, players.enc


def context(request, rows, index=None):
    api.original(request)
    if index is None:
        if request["case"] != "observed":
            raise ValueError("A new draft must supply its own readings")
        return [request], 0, 1
    m = layout.m
    k, pos = divmod(m.index(index), p.GROUP)
    group = [
        layout.request(rows, i, request["case"]) for i in range(k * p.GROUP, (k + 1) * p.GROUP)
    ]
    if group[pos] != request or p.GROUP % enc.MICRO:
        raise ValueError("Changed inspection request or batch")
    return group, pos, enc.MICRO


@torch.no_grad()
def single(player, files, states, ids, position, request, policy, seed, check, priors):
    """The saved control and new requests use identical final-layer selection."""
    if (
        len(states) not in (1, p.GROUP)
        or type(position) is not int
        or not 0 <= position < len(states)
        or ids.shape != (len(states), api.m.D)
    ):
        raise ValueError("Unexpected player batch or index")
    values = {}
    for name in api.required(policy, seed):
        check(force=True)
        if name == "base":
            players.zero(player)
        else:
            role, path, pin = files[name]
            run.restore(path, pin, player)
        out = player(*states.take(slice(None)))
        scores = run.paired(out, out, ids) if name == "base" else run.select(out, ids, role)
        values[name] = scores[position : position + 1].contiguous().cpu().numpy()
    return api.describe(request, policy, seed, values, priors), values


def predict(request, policy, seed, folder, ck, *, index=None, sha256=None, guard=False):
    from . import inspection_package as pkg

    api.required(policy, seed)
    stamp = pkg.verify(folder, sha256)
    rows = layout.questions(folder)
    group, j, micro = context(request, rows, index)
    training = layout.read(folder / "inspection-fit.json")
    plan = training["plan"]
    files = layout.paths(folder, training)
    priors = layout.priors(folder)
    codec, tok = enc.common.encoder(ck)
    words = [x["draft"] for x in group]
    states = np.stack([api.m.state(x["model_input"]) for x in group])
    tokens = enc.batch(codec, words, states, exhaustive=True)
    ref = layout.read(folder / "inspection-tokens.json")["groups"]["0"]["tokens"]
    if (
        tok != plan["tokenizer"]
        or codec.revision != plan["revision"]
        or any(tokens.description[k] != ref[k] for k in ("width", "used", "queries", "vocabulary"))
    ):
        raise ValueError("Different checkpoint or prompt structure")
    columns = run.previous.columns(words)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        hidden = run.cache.prefill(net, tokens.ids, check, batch=micro)
        enc.prefix.validate(hidden, len(group))
        values = run.fit.States(hidden.cuda(), tokens.lengths.cuda())
        ids = torch.as_tensor(columns, device="cuda")
        out, raw = single(player, files, values, ids, j, request, policy, seed, check, priors)
    if index is not None:
        block, pos = divmod(index, p.WIDTH)
        expected = layout.scores(folder, request["case"], block)
        if any(v.tobytes() != expected[name][pos].tobytes() for name, v in raw.items()):
            raise ValueError("Indexed scores changed on this GPU stack")
    return dict(
        model=stamp["sha256"],
        index=index,
        batch=len(group),
        microbatch=micro,
        inputs=tokens.description["inputs"],
        **out,
    )
