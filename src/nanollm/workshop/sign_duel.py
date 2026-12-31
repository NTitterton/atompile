"""Score a new wheel or reproduce one of the 196 recorded GPT-OSS forecasts."""

from __future__ import annotations

import numpy as np
import torch

from atompile import sign_release as layout

from . import sign_players as players

api, p = layout.api, layout.p
run, enc = players.run, players.enc


def standalone(codec, request):
    """One wheel needs four rotations. Do not borrow the three adjacent wheels."""
    x = api.question(request)
    vocab = [codec.single(q) for q in enc.prefix.WORDS]
    if tuple(enc.prefix.WORDS) != tuple("ABCDEF01234567") or len(set(vocab)) != 14:
        raise ValueError("Changed action vocabulary")
    entries = [enc.encode(codec, x, k, vocab[6:8], exhaustive=True) for k in p.SHIFTS]
    _, ids, pos = zip(*entries, strict=True)
    ids = np.array(ids, np.int64)
    pos = np.array(pos, np.int64)
    return enc.prefix.Inputs(
        torch.from_numpy(ids),
        torch.from_numpy(pos),
        dict(
            inputs=enc.mark(ids),
            positions=enc.mark(pos),
            width=enc.WIDTH,
            used=enc.USED,
            queries=enc.HEIGHT,
            vocabulary=vocab,
        ),
    )


def context(codec, request, rows, index=None):
    """Retain microbatch and final batch dimensions when checking an indexed example."""
    x = api.question(request)
    if index is None:
        return standalone(codec, x), 0
    count = p.GROUP // api.VIEWS
    group, position = divmod(api.index(index), count)
    if (
        layout.request(rows, index) != x
        or p.GROUP % api.VIEWS
        or api.VIEWS != enc.MICRO
        or any(n % p.GROUP for n in layout.c.CONTEXTS)
    ):
        raise ValueError("Unexpected indexed forecast or batch")
    part = rows[group * count : (group + 1) * count]
    return enc.batch(codec, part, exhaustive=True), position * api.VIEWS


@torch.no_grad()
def single(player, files, states, pos, request, policy, seed, check):
    n = len(states)
    if n not in (api.VIEWS, p.GROUP) or type(pos) is not int or not 0 <= pos < n or pos % api.VIEWS:
        raise ValueError("Expected four aligned questions per wheel")
    logits = {}
    for key in api.required(policy, seed):
        check(force=True)
        if key == "base":
            players.shared.zero(player)
        else:
            _, path, h = files[key]
            run.prior.restore(path, h, player)
        values = player(*states.take(slice(None)))
        if values.shape != (n, 2 * p.COLS) or values.dtype != torch.float32:
            raise ValueError("Unexpected readout shape")
        logits[key] = values[pos : pos + api.VIEWS].contiguous().cpu().numpy().copy()
    return api.describe(request, policy, seed, logits), logits


def predict(request, policy, seed, folder, ck, *, index=None, sha256=None, guard=False):
    from . import sign_package as pkg

    api.required(policy, seed)
    api.question(request)
    stamp = pkg.verify(folder, sha256)
    training = layout.read(folder / "sign-fit.json")
    plan = training["plan"]
    files = layout.paths(folder, training)
    codec, tok = enc.common.encoder(ck)
    tokens, pos = context(codec, request, layout.questions(folder), index)
    ref = layout.read(folder / "sign-tokens.json")["groups"]["test"]["0"]["tokens"]
    if (
        tok != plan["tokenizer"]
        or codec.revision != plan["revision"]
        or any(tokens.description[k] != ref[k] for k in ("width", "used", "queries", "vocabulary"))
    ):
        raise ValueError("Different checkpoint or marker structure")
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        hidden = run.cache.prefill(net, tokens.ids, check, batch=enc.MICRO)
        enc.prefix.validate(hidden, len(tokens.ids))
        states = run.fit.States(hidden.cuda(), tokens.lengths.cuda())
        out, raw = single(player, files, states, pos, request, policy, seed, check)
    if index is not None:
        part, _ = api.location(index)
        expected = api.choose(layout.scores(folder, part), index, policy, seed)
        if any(v.tobytes() != expected[k].tobytes() for k, v in raw.items()):
            raise ValueError("Indexed scores changed on this GPU stack")
    return dict(
        model=stamp["sha256"],
        index=index,
        batch=len(tokens.ids),
        microbatch=enc.MICRO,
        inputs=tokens.description["inputs"],
        **out,
    )
