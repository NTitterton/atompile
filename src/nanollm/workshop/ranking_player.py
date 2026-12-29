"""Convert per-edit ratings into one physical action and a simultaneous tester."""

from __future__ import annotations

import numpy as np
import torch

from atompile import ranking_choices as c
from nanollm.posttrain import backbone

from . import ranking_players as run
from . import sector_player as sector

r, fit = run.r, run.fit
key = sector.key


def describe(obs, policy, seed, logits):
    name = key(policy, seed)

    def values(k):
        return c.aggregate([logits[k]], k, 1)[0]

    estimates = values(name)[:6]
    physical, i = c.rank.physical(obs, estimates)
    answer = dict(
        policy=policy,
        seed=seed,
        physical=c.game.LETTERS[i],
        scores=physical.tolist(),
        order=c.rank.ordering(obs),
        ratings=estimates.tolist(),
    )
    if policy == "league":
        role = fit.name(seed, "tester")
        base = values("base")[6:]
        raw = values(role)
        with np.errstate(over="ignore"):
            delta = raw - base
        if not np.isfinite(delta).all():
            raise ValueError("Invalid sector readout")
        j = int(delta.argmax())
        answer["tester"] = dict(
            sector=j,
            start_degree=45 * j,
            stop_degree=45 * (j + 1),
            logits=delta.tolist(),
            raw=raw.tolist(),
            base=base.tolist(),
        )
    return answer


def recorded(observations, doc, raw, view, policy, seed, i=0):
    if view not in c.rank.VIEWS or type(i) is not int or not 0 <= i < len(observations):
        raise ValueError("Unknown view or measurement")
    obs = observations[i]
    name = key(policy, seed)
    inputs = {k: v[i] for k, v in raw.items()}
    d = describe(obs, policy, seed, inputs)
    expected = doc["views"][view]["choices"]
    if c.game.LETTERS.index(d["physical"]) != expected[name][i] or (
        policy == "league" and d["tester"]["sector"] != expected[fit.name(seed, "tester")][i]
    ):
        raise ValueError("Changed physical decision")
    return dict(
        index=i, view=view, observation=obs, prompts=c.rank.questions(obs, view), decision=d
    )


@torch.no_grad()
def query(net, codec, batch, obs, view, policy, seed, weights, check):
    name = key(policy, seed)
    if (
        len(batch) != 1
        or view not in c.rank.VIEWS
        or batch.order[0].tolist() != c.rank.ordering(obs)
    ):
        raise ValueError("Expected a single canonical menu")
    states, _ = run.extract(net, batch, {}, check, view)
    torch.manual_seed(r.seeds()[0])
    model = r.Player(net, codec)

    def read(k):
        check(force=True)
        if k != "base":
            model.use(weights(seed, k))
        item = model.ratings(*states.take(slice(0, 1)))
        key = "base" if k == "base" else fit.name(seed, k)
        return c.compress(item.cpu().numpy(), key)[0].tolist()

    raw = {}
    if policy == "league":
        raw["base"] = read("base")
        raw[fit.name(seed, "tester")] = read("tester")
    raw[name] = read(policy)
    return describe(obs, policy, seed, raw)


def predict(obs, view, policy, seed, folder, checkpoints, *, sha256=None, guard=False):
    """Predict one menu without access to any of its test results."""
    from . import ranking_package as pkg

    key(policy, seed)
    questions = c.rank.questions(obs, view)
    stamp = pkg.verify(folder, sha256)
    codec, tokenizer = run.p.common.encoder(checkpoints)
    group = run.enc.tokenize([obs], codec, view)
    training = fit.read(folder / "training.json")["views"][view]["run"]["prefix_plan"]
    if (
        tokenizer != training["tokenizer"]
        or codec.revision != training["revision"]
        or group.description["vocabulary"] != training["tokens"]["vocabulary"]
    ):
        raise ValueError("Changed tokenizer")

    def load(s, k):
        return fit.fit.reader(pkg.weights(folder, view, s, k))

    with run.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        answer = query(net, codec, group, obs, view, policy, seed, load, check)
    return dict(
        model=stamp["sha256"],
        view=view,
        prompts=questions,
        inputs=group.description["inputs"],
        decision=answer,
    )
