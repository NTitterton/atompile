"""Run the load-aware GPT-OSS designer with either presentation of the same gear."""

from __future__ import annotations

from dataclasses import asdict

import torch

from nanollm.posttrain import backbone

from . import feedback_players as players
from . import pair_designer as previous

p, r, m = players, players.r, players.moves
api, q, g, fit = m.api, players.q, previous.g, players.fit


def task(request, probe, view):
    if not isinstance(request, api.Request) or view not in m.VIEWS:
        raise ValueError("Expected a Load Feedback request and prompt view")
    # The old action decoder wants the nominal placement, without a phase shift.
    # It uses no angles or trial results. The two grid phases belong to the probe.
    original = g.Request(request.span, request.axial, request.register, 0, request.first)
    previous.validate(original, probe)
    if request.loads != original.loads:
        raise ValueError("Changed load labels")
    return original


def finish(answer, request, probe, view):
    text = api.render(request, probe, p.b.t.excluded(), informed=view == "informed")
    plain = api.render(request, probe, p.b.t.excluded(), informed=False)
    if answer["feedback"] != probe.pack() or answer["prompt"] != plain:
        raise ValueError("Unmatched observations")
    return dict(answer, request=asdict(request), view=view, prompt=text, phases=list(api.PHASES))


def describe(request, probe, policy, seed, raw, view):
    record = previous.describe(task(request, probe, view), probe, policy, seed, raw)
    return finish(record, request, probe, view)


def context(request, probe, index, probes, view):
    task(request, probe, view)
    if index is None:
        if probes is not None:
            raise ValueError("No neighbors for new inputs")
        return [api.render(request, probe, p.b.t.excluded(), informed=view == "informed")], 0, 1
    n = q.enc.settings()["batch"]
    group, j = divmod(g.integer(index, m.N), n)
    if (
        probes is None
        or len(probes) != m.N
        or request != api.REQUESTS[index]
        or probes[index].pack() != probe.pack()
        or n % q.enc.MICRO
        or m.N % n
    ):
        raise ValueError("Missing original batch")
    ix = slice(group * n, (group + 1) * n)
    return q.prompts(api.REQUESTS[ix], probes[ix], informed=view == "informed"), j, q.enc.MICRO


def recorded(doc, values, probes, policy, seed, i=0, view="informed", trained="informed"):
    name = previous.key(policy, seed)
    g.integer(i, m.N)
    if (trained, view) not in m.CROSSES or len(probes) != m.N:
        raise ValueError("Incomplete presentations")
    raw = m.group(values[view], trained, view, i)
    result = describe(api.REQUESTS[i], probes[i], policy, seed, raw, view)
    decision = result["decision"]
    label = "additive" if name == "base" else m.key(trained, view, name)
    picks = doc["picks"]
    if (
        picks["actions"][label][i] != decision["action"]
        or picks["words"][label][i] != decision["word"]
        or picks["actions"]["additive"][i] != decision["additive"]
        or policy == "league"
        and picks["testers"][m.key(trained, view, m.a.label(seed, "tester"))][i]
        != decision["tester"]["index"]
    ):
        raise ValueError("Wrong saved answer")
    return dict(index=i, trained=trained, **result)


@torch.no_grad()
def single(net, codec, states, pos, request, probe, policy, seed, load, check, view):
    result = previous.single(
        net, codec, states, pos, task(request, probe, view), probe, policy, seed, load, check
    )
    return finish(result, request, probe, view)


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
    from . import feedback_package as pkg

    previous.key(policy, seed)
    prompts, j, micro = context(request, probe, index, probes, view)
    stamp = pkg.verify(folder, sha256)
    codec, tok = q.enc.common.encoder(checkpoints)
    training = fit.read(folder / "training.json")["run"]["prefix_plan"]
    words = q.old.vocabulary(codec)
    batch = q.tokenize(prompts, codec, words, exhaustive=True)
    if (
        tok != training["tokenizer"]
        or codec.revision != training["revision"]
        or words != training["actions"]
        or any(
            batch.description[k] != training["tokens"][k] for k in ("offsets", "suffix", "width")
        )
    ):
        raise ValueError("Different prompt vocabulary")

    def load(s, role):
        return fit.fit.reader(pkg.weights(folder, s, role))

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
        trained="informed",
        inputs=batch.description["inputs"],
        **out,
    )
