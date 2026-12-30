"""Apply one of the plain or load-aware designers to 49 observed trials."""

from __future__ import annotations

import torch

from nanollm.posttrain import backbone

from . import feedback_designer as original
from . import reply_players as players

moves, r, fit = players.moves, players.r, players.fit
previous, api, q, g = original.previous, original.api, original.q, original.g


def describe(request, probe, policy, seed, raw, view):
    name = moves.key(view, seed, policy)
    # Both objectives predict trial scores. Use the single-designer decoder,
    # without the extra learned tester associated with league adapters.
    inputs = {"base": raw["base"], previous.key("direct", seed): raw[name]}
    response = original.describe(request, probe, "direct", seed, inputs, view)
    response["decision"]["policy"] = policy
    return response


def recorded(doc, values, probes, policy, seed, i=0, view="informed"):
    name = moves.key(view, seed, policy)
    g.integer(i, moves.N)
    if len(probes) != moves.N:
        raise ValueError("Need the complete ordered probes")
    raw = {k: values[view][k][i] for k in ("base", name)}
    answer = describe(api.REQUESTS[i], probes[i], policy, seed, raw, view)
    decision = answer["decision"]
    if any(
        doc["picks"][k][name][i] != decision[x]
        for k, x in (("actions", "action"), ("words", "word"))
    ):
        raise ValueError("Changed recorded proposal")
    return dict(index=i, trained=view, **answer)


@torch.no_grad()
def single(net, codec, states, pos, request, probe, policy, seed, load, check, view):
    moves.key(view, seed, policy)

    def adapter(s, role):
        if s != seed or role != "direct":
            raise ValueError("Wrong adapter")
        return load(s, policy)

    result = original.single(
        net, codec, states, pos, request, probe, "direct", seed, adapter, check, view
    )
    result["decision"]["policy"] = policy
    return result


@torch.no_grad()
def predict(
    request,
    probe,
    policy,
    seed,
    folder,
    checkpoints,
    *,
    index=None,
    probes=None,
    sha256=None,
    guard=False,
    view="informed",
):
    from . import reply_package as pkg

    moves.key(view, seed, policy)
    prompts, j, micro = original.context(request, probe, index, probes, view)
    stamp = pkg.verify(folder, sha256)
    codec, tok = q.enc.common.encoder(checkpoints)
    presentation = fit.read(folder / "evaluation.json")[view]
    words = q.old.vocabulary(codec)
    batch = q.tokenize(prompts, codec, words, exhaustive=True)
    if (
        presentation["informed"] != (view == "informed")
        or tok != presentation["tokenizer"]
        or codec.revision != presentation["revision"]
        or words != presentation["actions"]
        or any(
            batch.description[k] != presentation["tokens"][k]
            for k in ("offsets", "suffix", "width")
        )
    ):
        raise ValueError("Different prompt vocabulary")

    def load(s, role):
        return fit.fit.reader(pkg.weights(folder, view, s, role))

    plan = dict(mode="single", microbatch=micro, tokens=batch.description)
    with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = r.blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        hidden, _ = q.extract(net, batch, plan, check)
        states = fit.States(hidden.cuda(), batch.lengths.cuda())
        out = single(net, codec, states, j, request, probe, policy, seed, load, check, view)
    return dict(
        model=stamp["sha256"],
        index=index,
        batch=len(prompts),
        microbatch=micro,
        trained=view,
        inputs=batch.description["inputs"],
        **out,
    )
