"""Use Whole Pattern on a new placement or replay a recorded simultaneous move."""

from __future__ import annotations

from dataclasses import asdict

import torch

from atompile import pattern_choices as choices
from nanollm.posttrain import backbone

from . import blocks
from . import pattern_players as p

a, g, r, fit, enc = choices.a, choices.game, p.r, p.fit, p.enc


def key(policy, seed):
    if policy == "base" and seed is None:
        return "base"
    if policy not in g.ARMS[:3] or type(seed) is not int:
        raise ValueError("Use base without a seed or a trained designer and a seed")
    return a.label(seed, policy)


def describe(request, policy, seed, logits):
    name = key(policy, seed)

    def scores(k):
        return choices.values(k, [logits[k]], 1)

    z = scores(name)[:, :64].reshape(1, 16, 4)
    word = a.choice(z)[0]
    result = dict(
        policy=policy,
        seed=seed,
        word=word,
        masks=[g.MASKS[int(x)] for x in word],
        cut_logits=z[0].tolist(),
    )
    if policy == "league":
        baseline = scores("base")[:, 64:]
        raw = scores(a.label(seed, "tester"))
        delta = a.attack(raw, baseline)
        i = int(delta[0].argmax())
        result["tester"] = dict(
            index=i,
            load_pN_nm=request.loads[i],
            logits=delta[0].tolist(),
            raw=raw[0].tolist(),
            base=baseline[0].tolist(),
        )
    return dict(request=asdict(request), prompt=g.prompt(request), decision=result)


def recorded(doc, raw, policy, seed, i=0):
    """CPU only. No test torque values, outcomes or optimizer labels needed."""
    q = g.requests("test")[g.integer(i, choices.N)]
    name = key(policy, seed)
    entry = describe(q, policy, seed, {k: v[i] for k, v in raw.items()})
    value = entry["decision"]
    if (
        doc["picks"]["designs"][name][i] != value["word"]
        or policy == "league"
        and doc["picks"]["testers"][a.label(seed, "tester")][i] != value["tester"]["index"]
    ):
        raise ValueError("Different committed decisions")
    return dict(index=i, **entry)


def context(request, index):
    """Preserve the evaluation batch for a known ID. New requests run alone."""
    if index is None:
        return [g.prompt(request)], 0, 1
    n = enc.settings()["batch"]
    start, j = divmod(g.integer(index, choices.N), n)
    cases = g.requests("test")[start * n : (start + 1) * n]
    if len(cases) != n or n % enc.MICRO or request != cases[j]:
        raise ValueError("The input does not match the requested test group")
    return [g.prompt(v) for v in cases], j, enc.MICRO


@torch.no_grad()
def single(net, codec, states, position, request, policy, seed, load, check):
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
    return describe(request, policy, seed, raw)


def predict(request, policy, seed, folder, checkpoints, *, index=None, sha256=None, guard=False):
    """Load one or both roles from a verified bundle, without consulting the torque panels."""
    from . import pattern_package as pkg

    key(policy, seed)
    prompts, j, micro = context(request, index)
    stamp = pkg.verify(folder, sha256)
    codec, tok = enc.common.encoder(checkpoints)
    group = enc.tokenize(prompts, codec, exhaustive=True)
    prefix = fit.read(folder / "training.json")["run"]["prefix_plan"]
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
        return fit.fit.reader(pkg.weights(folder, s, role))

    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        hidden = p.cache.prefill(net, group.ids, check, batch=micro)
        enc.prefix.validate(hidden, len(prompts))
        states = fit.States(hidden.cuda(), group.lengths.cuda())
        out = single(net, codec, states, j, request, policy, seed, load, check)
    return dict(
        model=stamp["sha256"],
        index=index,
        batch=len(prompts),
        microbatch=micro,
        inputs=group.description["inputs"],
        **out,
    )
