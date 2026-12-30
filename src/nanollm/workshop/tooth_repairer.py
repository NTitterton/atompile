"""Select a single tooth repair from the same prompts as the ranked controls."""

from __future__ import annotations

from dataclasses import asdict

import torch

from atompile import pattern_choices as choices
from nanollm.posttrain import backbone

from . import combination_player as original
from . import one_tooth_players as players

p, fit, enc, r = players.p, players.f.fit, players.p.enc, players.f.r
b, g, task = players.b, players.g.q.game, players.g
q, a, blocks = task.q, task.strategy, p.blocks
key, validate = original.key, original.validate


def describe(request, feedback, mode, policy, seed, raw):
    validate(request, feedback)
    name = key(policy, seed)
    estimated, banned = task.guess(feedback, b.t.excluded())
    bias = task.prior(mode, estimated[None], 2)
    unmodified = choices.values("base", [raw["base"]], 1)
    adapted = choices.values(name, [raw[name]], 1)[:, :64]
    z = task.logits(adapted - unmodified[:, :64], bias)[0]
    index = int(z.argmax())
    seq = task.drawings(feedback)
    changed = None if index == 0 else (index - 1) // 3
    result = dict(
        policy=policy,
        seed=seed,
        action=index,
        tooth=changed,
        rank=(index - 1) % 3 + 1 if index else 0,
        original=q.encode(seq[0]),
        word=q.encode(seq[index]),
        masks=[g.MASKS[int(i)] for i in seq[index]],
        illegal=bool(banned[index]),
        additive=int(estimated.max(1).argmin()),
        scores=z.tolist(),
        prior=bias[0].tolist(),
        logits=adapted[0].tolist(),
        base=unmodified[0, :64].tolist(),
    )
    if policy == "league":
        label = a.label(seed, "tester")
        other = choices.values(label, [raw[label]], 1)
        delta = a.attack(other, unmodified[:, 64:])[0]
        i = int(delta.argmax())
        result["tester"] = dict(
            index=i,
            load_pN_nm=request.loads[i],
            logits=delta.tolist(),
            raw=other[0].tolist(),
            base=unmodified[0, 64:].tolist(),
        )
    return dict(
        request=asdict(request),
        feedback=feedback.pack(),
        mode=mode,
        prompt=q.prompt(request, feedback, "ranked"),
        decision=result,
    )


def recorded(doc, raw, probes, mode, policy, seed, i=0):
    g.integer(i, players.decoder.N)
    if len(probes) != players.decoder.N or mode not in task.MODES:
        raise ValueError("Incomplete observation or unexpected decoder")
    key_name = mode + "/" + key(policy, seed)
    ratings = {k: raw[mode + "/" + k][i] for k in choices.PLAYERS}
    reply = describe(q.TEST[i], probes[i], mode, policy, seed, ratings)
    picks = doc["picks"]
    entry = reply["decision"]
    if (
        picks["actions"][key_name][i] != entry["action"]
        or picks["designs"][key_name][i] != entry["word"]
        or picks["actions"]["additive"][i] != entry["additive"]
        or (
            policy == "league"
            and picks["testers"][mode + "/" + a.label(seed, "tester")][i]
            != entry["tester"]["index"]
        )
    ):
        raise ValueError("Different public decision")
    return dict(index=i, **reply)


@torch.no_grad()
def single(net, codec, states, position, request, feedback, mode, policy, seed, load, check):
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

    raw = {"base": values("base")}
    if policy == "league":
        raw[a.label(seed, "tester")] = values("tester")
    if name != "base":
        raw[name] = values(policy)
    return describe(request, feedback, mode, policy, seed, raw)


def predict(
    request,
    feedback,
    mode,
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
    from . import repair_package as pkg

    key(policy, seed)
    prompts, j, micro = original.context(request, feedback, "ranked", index, probes)
    stamp = pkg.verify(folder, sha256)
    codec, tok = enc.common.encoder(checkpoints)
    group = enc.tokenize(prompts, codec, exhaustive=True)
    prefix = fit.read(pkg.directory(folder, mode) / "training.json")["run"]["prefix_plan"]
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
        return fit.fit.reader(pkg.weights(folder, mode, s, role))

    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        hidden = p.cache.prefill(net, group.ids, check, batch=micro)
        enc.prefix.validate(hidden, len(prompts))
        states = fit.States(hidden.cuda(), group.lengths.cuda())
        out = single(net, codec, states, j, request, feedback, mode, policy, seed, load, check)
    return dict(
        model=stamp["sha256"],
        index=index,
        batch=len(prompts),
        microbatch=micro,
        inputs=group.description["inputs"],
        **out,
    )
