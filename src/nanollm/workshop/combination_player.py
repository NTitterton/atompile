"""Apply physical or cost-ranked tooth answers to 49 single-edit observations."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from atompile import pattern_choices as choices
from nanollm.posttrain import backbone

from . import blocks
from . import combination_players as players
from . import pattern_players as p

q, b = players.q, players.b

a, g, r, fit, enc = choices.a, choices.game, p.r, p.fit, p.enc


def key(policy, seed):
    if policy == "base" and seed is None:
        return "base"
    if policy not in g.ARMS[:3] or type(seed) is not int:
        raise ValueError("Use base without a seed or a trained designer and a seed")
    return a.label(seed, policy)


def validate(request, feedback):
    if (
        not isinstance(request, g.Request)
        or request.phase != 0
        or not isinstance(feedback, q.Feedback)
        or feedback.phases != 2
    ):
        raise ValueError("Expected phase zero and 512-angle measurements")


def describe(request, feedback, order, policy, seed, logits):
    validate(request, feedback)
    name = key(policy, seed)
    ranking = q.order(order, feedback)
    raw = choices.values(name, [logits[name]], 1)[0, :64].reshape(16, 4)
    physical = np.empty_like(raw)
    np.put_along_axis(physical, ranking, raw, axis=1)
    word = a.choice(physical[None])[0]
    picked = ranking.argsort(axis=1)[np.arange(16), q.digits(word)]
    out = dict(
        policy=policy,
        seed=seed,
        word=word,
        masks=[g.MASKS[int(d)] for d in word],
        columns=picked.tolist(),
        answer_logits=raw.tolist(),
        cut_logits=physical.tolist(),
    )
    if policy == "league":
        baseline = choices.values("base", [logits["base"]], 1)[:, 64:]
        opponent = a.label(seed, "tester")
        tester = choices.values(opponent, [logits[opponent]], 1)
        delta = a.attack(tester, baseline)
        i = int(delta[0].argmax())
        out["tester"] = dict(
            index=i,
            load_pN_nm=request.loads[i],
            logits=delta[0].tolist(),
            raw=tester[0].tolist(),
            base=baseline[0].tolist(),
        )
    return dict(
        request=asdict(request),
        feedback=feedback.pack(),
        order=order,
        prompt=q.prompt(request, feedback, order),
        decision=out,
    )


def recorded(doc, raw, probes, policy, seed, i=0):
    g.integer(i, players.plays.N)
    if len(probes) != players.plays.N:
        raise ValueError("Missing feedback")
    name = key(policy, seed)
    record = describe(
        q.TEST[i], probes[i], doc["order"], policy, seed, {k: t[i] for k, t in raw.items()}
    )
    picked = record["decision"]
    if (
        doc["picks"]["designs"][name][i] != picked["word"]
        or policy == "league"
        and doc["picks"]["testers"][a.label(seed, "tester")][i] != picked["tester"]["index"]
    ):
        raise ValueError("Different committed decisions")
    return dict(index=i, **record)


def context(request, feedback, order, index, probes=None):
    """Preserve the original batch of 16 for a published query."""
    validate(request, feedback)
    if index is None:
        if probes is not None:
            raise ValueError("No neighbors for unrecorded input")
        return [q.prompt(request, feedback, order)], 0, 1
    if probes is None or len(probes) != players.plays.N:
        raise ValueError("Missing prompt group")
    n = enc.settings()["batch"]
    block, j = divmod(g.integer(index, players.plays.N), n)
    group = slice(block * n, (block + 1) * n)
    if (
        n % enc.MICRO
        or len(q.TEST[group]) != n
        or q.TEST[index] != request
        or probes[index].pack() != feedback.pack()
    ):
        raise ValueError("Different question or missing batch")
    return (
        [q.prompt(x, y, order) for x, y in zip(q.TEST[group], probes[group], strict=True)],
        j,
        enc.MICRO,
    )


@torch.no_grad()
def single(net, codec, states, position, request, feedback, order, policy, seed, load, check):
    """Use the same restricted vocabulary as the original batched run."""
    name = key(policy, seed)
    g.integer(position, len(states))
    torch.manual_seed(r.SEEDS[0])
    model = r.Player(net, codec)

    def values(role):
        check(force=True)
        if role != "base":
            model.use(load(seed, role))
        z, _ = fit.score(net, model, states, check)
        if z.shape != (len(states), 72) or z.dtype != torch.float32:
            raise ValueError("Unexpected pattern model readout")
        row = z[position]
        if role != "base":
            row = row[64:] if role == "tester" else row[:64]
        return row.tolist()

    raw = {}
    if policy == "league":
        raw["base"] = values("base")
        raw[a.label(seed, "tester")] = values("tester")
    raw[name] = values(policy)
    return describe(request, feedback, order, policy, seed, raw)


def predict(
    request,
    feedback,
    order,
    policy,
    seed,
    folder,
    checkpoints,
    *,
    index=None,
    probes=None,
    sha256=None,
    guard=False,
):
    """Load one or both roles from a verified bundle, without consulting the torque panels."""
    from . import combination_package as pkg

    key(policy, seed)
    prompts, j, micro = context(request, feedback, order, index, probes)
    stamp = pkg.verify(folder, sha256)
    codec, tok = enc.common.encoder(checkpoints)
    group = enc.tokenize(prompts, codec, exhaustive=True)
    prefix = fit.read(pkg.directory(folder, order) / "training.json")["run"]["prefix_plan"]
    if (
        tok != prefix["tokenizer"]
        or codec.revision != prefix["revision"]
        or any(
            group.description[k] != prefix["tokens"][k]
            for k in ("offsets", "suffix", "width", "vocabulary")
        )
    ):
        raise ValueError("Different tokenizer or markers")

    def load(s, role):
        return fit.fit.reader(pkg.weights(folder, order, s, role))

    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        hidden = p.cache.prefill(net, group.ids, check, batch=micro)
        enc.prefix.validate(hidden, len(prompts))
        states = fit.States(hidden.cuda(), group.lengths.cuda())
        out = single(net, codec, states, j, request, feedback, order, policy, seed, load, check)
    return dict(
        model=stamp["sha256"],
        index=index,
        batch=len(prompts),
        microbatch=micro,
        inputs=group.description["inputs"],
        **out,
    )
