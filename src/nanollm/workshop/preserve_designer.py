"""One legal tooth edit with a GPT-OSS-120B correction to the estimate of a protected repair."""

from __future__ import annotations

import torch

from atompile import preserve_designer as api
from nanollm.posttrain import backbone

from . import protected_players as p

r, fit, enc = p.r, p.fit, p.enc
old = enc.old


def api_bank(bank, case):
    if len(bank) != api.games.N:
        raise ValueError("Different original questions")
    return [
        api.question(row["draft"], bank[(i + int(case == "shifted")) % len(bank)]["passed"], case)
        for i, row in enumerate(bank)
    ]


def context(request, bank, index=None):
    """Run a new request alone or reproduce its original 16-row group."""
    api.observed(request)
    if index is None:
        return [request["prompt"]], 0, 1
    bank = api_bank(bank, request["case"])
    if type(index) is not int or not 0 <= index < api.games.N or len(bank) != api.games.N:
        raise ValueError("Missing test input or invalid index")
    n = enc.settings()["batch"]
    group, offset = divmod(index, n)
    rows = bank[n * group : n * (group + 1)]
    if len(rows) != n or rows[offset] != request or n % old.MICRO:
        raise ValueError("Changed test group")
    return [api.observed(x)["prompt"] for x in rows], offset, old.MICRO


@torch.no_grad()
def single(
    net, codec, states, position, request, policy, seed, load, check, coefficients, transitions
):
    if type(position) is not int or not 0 <= position < len(states):
        raise ValueError("Outside final layer batch")
    torch.manual_seed(r.SEEDS[0])
    player = r.Player(net, codec)
    values = {}
    for key in api.required(policy, seed, request["case"]):
        check(force=True)
        if key != "base":
            arm, s = key.split("-")
            player.use(load(int(s), arm))
        z, _ = fit.score(net, player, states, check)
        if z.shape != (len(states), 72) or z.dtype != torch.float32:
            raise ValueError("Expected 72 raw answers per request")
        row = z[position]
        if key != "base":
            row = row[64:] if key in api.c.old.TESTERS else row[:64]
        values[key] = row.tolist()
    return api.describe(request, policy, seed, values, coefficients, transitions)


def predict(request, policy, seed, folder, ck, *, index=None, sha256=None, guard=False):
    from . import preserve_package as pkg

    api.required(policy, seed, request["case"])
    stamp = pkg.verify(folder, sha256)
    bank = fit.read(folder / "questions.json")
    coefficients = fit.read(folder / "prior.json")["weights"]["neighbors"]
    transitions = api.p.Statistics.unpack(fit.read(folder / "transitions.json"))
    prompts, j, micro = context(request, bank, index)
    codec, tok = old.common.encoder(ck)
    group = old.tokenize(prompts, codec, exhaustive=True)
    prefix = fit.read(folder / "training.json")["run"]["prefix_plan"]
    if (
        tok != prefix["tokenizer"]
        or codec.revision != prefix["revision"]
        or any(
            group.description[k] != prefix["tokens"][k]
            for k in ("offsets", "suffix", "width", "vocabulary")
        )
    ):
        raise ValueError("Changed GPT-OSS spelling or markers")

    def load(s, role):
        return fit.fit.reader(pkg.weights(folder, s, role))

    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        hidden = p.cache.prefill(net, group.ids, check, batch=micro)
        old.prefix.validate(hidden, len(prompts))
        states = fit.States(hidden.cuda(), group.lengths.cuda())
        out = single(
            net, codec, states, j, request, policy, seed, load, check, coefficients, transitions
        )
    return dict(
        model=stamp["sha256"],
        index=index,
        batch=len(prompts),
        microbatch=micro,
        inputs=group.description["inputs"],
        **out,
    )
