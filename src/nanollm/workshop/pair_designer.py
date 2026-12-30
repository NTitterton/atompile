"""Run a GPT-OSS designer or its load tester with only the 49 measurements."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from nanollm.posttrain import backbone

from . import combination_player as original
from . import pair_trial_players as players

m, f, b, p = players.decoder, players.f, players.b, players.p
task, g, q, a, r = m.g, m.g.game, m.g.q, m.a, p
blocks, enc, fit, W = p.blocks, p.enc, p.fit, m.W
key, validate = original.key, original.validate


def describe(request, feedback, policy, seed, raw):
    validate(request, feedback)
    name = key(policy, seed)

    def row(label):
        data = np.asarray(raw[label], dtype=np.float32)
        if data.shape != (m.width(label),) or not np.isfinite(data).all():
            raise ValueError("Invalid model response")
        return data

    pred, illegal = task.guess(feedback, b.t.excluded())
    seq = task.catalog(feedback.draft)
    idx = task.KNOWN + task.order(feedback)[1]
    estimates, words = pred[idx], seq[idx]
    baseline = task.choose(pred[: task.KNOWN], seq[: task.KNOWN])
    prior = task.prior(estimates.max(1)[None], 2)[0]
    base = row("base")
    trained = row(name)[:W]
    z = prior + (trained - base[:W])
    action = task.best(z, estimates, words)
    result = dict(
        policy=policy,
        seed=seed,
        action=action,
        start=action // 27,
        code=10 + action % 27,
        incumbent=q.encode(seq[baseline]),
        incumbent_cost=pred[baseline].tolist(),
        word=q.encode(words[action]),
        masks=[g.MASKS[int(v)] for v in words[action]],
        illegal=bool(illegal[idx[action]]),
        additive=task.choose(estimates, words),
        scores=z.tolist(),
        prior=prior.tolist(),
        logits=trained.tolist(),
        base=base[:W].tolist(),
    )
    if policy == "league":
        other = row(a.label(seed, "tester"))
        delta = other - base[W:]
        i = int(delta.argmax())
        result["tester"] = dict(
            index=i,
            load_pN_nm=request.loads[i],
            logits=delta.tolist(),
            raw=other.tolist(),
            base=base[W:].tolist(),
        )
    return dict(
        request=asdict(request),
        feedback=feedback.pack(),
        prompt=task.prompt(request, feedback, pred),
        decision=result,
    )


def recorded(doc, raw, probes, policy, seed, i=0):
    g.integer(i, m.N)
    if len(probes) != m.N:
        raise ValueError("Incomplete observations")
    label = key(policy, seed)
    reply = describe(q.TEST[i], probes[i], policy, seed, {k: raw[k][i] for k in m.PLAYERS})
    picks = doc["picks"]
    entry = reply["decision"]
    if (
        picks["actions"][label][i] != entry["action"]
        or picks["words"][label][i] != entry["word"]
        or picks["actions"]["additive"][i] != entry["additive"]
        or (
            policy == "league"
            and picks["testers"][a.label(seed, "tester")][i] != entry["tester"]["index"]
        )
    ):
        raise ValueError("Changed decision")
    return dict(index=i, **reply)


def context(request, feedback, index, probes=None):
    # Preserve the original batch boundary and the tokenizer's attention positions.
    _, j, micro = original.context(request, feedback, "ranked", index, probes)
    blocked = b.t.excluded()

    def prompt(req, obs):
        return task.prompt(req, obs, task.guess(obs, blocked)[0])

    if index is None:
        return [prompt(request, feedback)], j, micro
    n = enc.settings()["batch"]
    group = slice(index - j, index - j + n)
    return [prompt(x, y) for x, y in zip(q.TEST[group], probes[group], strict=True)], j, micro


@torch.no_grad()
def single(net, codec, states, position, request, feedback, policy, seed, load, check):
    """Use the same restricted vocabulary as the original batched run."""
    name = key(policy, seed)
    g.integer(position, len(states))
    torch.manual_seed(r.SEEDS[0])
    model = f.Player(net, codec)

    def values(role):
        check(force=True)
        if role != "base":
            model.use(load(seed, role))
        z, _ = fit.score(net, model, states, check)
        if z.shape != (len(states), W + 8) or z.dtype != torch.float32:
            raise ValueError("Unexpected pattern model readout")
        row = z[position]
        if role != "base":
            row = row[W:] if role == "tester" else row[:W]
        return row.tolist()

    raw = {"base": values("base")}
    if policy == "league":
        raw[a.label(seed, "tester")] = values("tester")
    if name != "base":
        raw[name] = values(policy)
    return describe(request, feedback, policy, seed, raw)


def predict(
    request,
    feedback,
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
    from . import pair_package as pkg

    key(policy, seed)
    prompts, j, micro = context(request, feedback, index, probes)
    stamp = pkg.verify(folder, sha256)
    codec, tok = enc.common.encoder(checkpoints)
    group = enc.tokenize(prompts, codec, exhaustive=True)
    prefix = fit.read(folder / "training.json")["run"]["prefix_plan"]
    if (
        tok != prefix["tokenizer"]
        or codec.revision != prefix["revision"]
        or f.query.vocabulary(codec) != prefix["actions"]
        or any(
            group.description[k] != prefix["tokens"][k]
            for k in ("offsets", "suffix", "width", "vocabulary")
        )
    ):
        raise ValueError("Different tokenizer or markers")

    def load(s, role):
        return fit.fit.reader(pkg.weights(folder, s, role))

    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        hidden = p.cache.prefill(net, group.ids, check, batch=micro)
        enc.prefix.validate(hidden, len(prompts))
        states = fit.States(hidden.cuda(), group.lengths.cuda())
        out = single(net, codec, states, j, request, feedback, policy, seed, load, check)
    return dict(
        model=stamp["sha256"],
        index=index,
        batch=len(prompts),
        microbatch=micro,
        inputs=group.description["inputs"],
        **out,
    )
