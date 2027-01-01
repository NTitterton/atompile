"""Score a support menu on the GPU with or without a stored drawing."""

from __future__ import annotations

import numpy as np
import torch

from atompile import support_release as layout

from . import support_choices as players

api, p = layout.api, layout.p
run, enc = players.run, players.enc


def standalone(codec, row):
    """Encode all four perspectives of one menu."""
    vocab = [codec.single(q) for q in enc.prefix.WORDS]
    if (
        tuple(enc.prefix.WORDS) != tuple("ABCDEF01234567")
        or len(set(vocab)) != 14
        or codec.pad in vocab
    ):
        raise ValueError("Different action vocabulary")
    entries = [enc.encode(codec, enc.question(row["inputs"], i), exhaustive=True) for i in p.SHIFTS]
    ids = np.array(entries, np.int64)
    pos = np.tile(np.array(enc.AT, np.int64), (len(ids), 1))
    return enc.prefix.Inputs(
        torch.from_numpy(ids),
        torch.from_numpy(pos),
        dict(
            inputs=enc.mark(ids),
            positions=enc.mark(pos),
            width=enc.WIDTH,
            used=enc.USED,
            queries=len(enc.AT),
            vocabulary=vocab,
        ),
    )


def context(codec, request, rows, index=None):
    """Retain microbatch and final batch dimensions when checking an indexed example."""
    x = api.request({k: request[k] for k in api.FIELDS})
    if index is None:
        return standalone(codec, request), 0
    count = p.BATCH // api.VIEWS
    group, position = divmod(api.index(index), count)
    if (
        layout.request(rows, index) != x
        or rows[index]["inputs"] != request["inputs"]
        or p.BATCH % api.VIEWS
        or api.VIEWS != enc.MICRO
        or any(n % p.BATCH for n in api.CONTEXTS)
    ):
        raise ValueError("Unexpected indexed support menu or batch")
    part = rows[group * count : (group + 1) * count]
    return enc.batch(codec, part, exhaustive=True), position * api.VIEWS


@torch.no_grad()
def single(player, files, states, pos, request, policy, seed, check):
    n = len(states)
    if n not in (api.VIEWS, p.BATCH) or type(pos) is not int or not 0 <= pos < n or pos % api.VIEWS:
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
        if values.shape != (n, layout.m.WIDTH) or values.dtype != torch.float32:
            raise ValueError("Unexpected readout shape")
        logits[key] = values[pos : pos + api.VIEWS].contiguous().cpu().numpy().copy()
    return api.describe(request, policy, seed, logits), logits


def predict(request, policy, seed, folder, ck, *, index=None, sha256=None, guard=False):
    from . import support_package as pkg

    api.required(policy, seed)
    api.request(request)
    stamp = pkg.verify(folder, sha256)
    training = layout.read(folder / "support-fit.json")
    plan = training["plan"]
    files = layout.paths(folder, training)
    codec, tok = enc.common.encoder(ck)
    row = api.expand(layout.read(folder / "support-questions.json")["features"], request)
    tokens, pos = context(codec, row, layout.questions(folder), index)
    ref = layout.read(folder / "support-tokens.json")["groups"]["test"]["0"]["tokens"]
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
        out, raw = single(player, files, states, pos, row, policy, seed, check)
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
