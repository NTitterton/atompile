"""Choose an equal-mass repair using the observed starts and the published estimates."""

from __future__ import annotations

from itertools import islice

import numpy as np

from . import neighbor_policy as prior
from . import preserve_repairs as games

p, g, s = games.p, games.g, games.s
network = games.network
c = network.m
SEEDS = network.SEEDS
POLICIES = (*prior.POLICIES, "fixed")
CASES = (*network.CASES, "explicit")


def question(word, passed, case="observed"):
    """Build a model input. For a shifted report supply the flags from the next drawing."""
    if case not in CASES:
        raise ValueError("Unknown report source")
    row = prior.question(word, passed)
    if case == "explicit":
        row["prompt"] = games.wording.revise(row["prompt"])
    return dict(**row, case=case)


def observed(request):
    if request != question(request["draft"], request["passed"], request["case"]):
        raise ValueError("Changed prompt, report or additional fields")
    return request


def required(policy, seed, case):
    if case not in CASES:
        raise ValueError("Unknown report source")
    if policy != "fixed":
        return prior.required(policy, seed)
    if case != "observed" or (seed is not None and (type(seed) is not int or seed not in SEEDS)):
        raise ValueError("Use a registered seed and original inputs for the fixed challenge")
    return ["base", *[f"fixed-{k}" for k in (SEEDS if seed is None else (seed,))]]


def estimates(request, coefficients, transitions):
    word = observed(request)["draft"]
    mask = np.asarray(request["passed"])[None]
    geometric = p.model.Prior(p.model.LOCAL, tuple(coefficients)).scores([word])
    return p.score_rows(transitions, [word], mask, geometric)


def describe(request, policy, seed, logits, coefficients, transitions):
    """Expose the prior, geometric contribution, legal scores and tester separately."""
    word = observed(request)["draft"]
    need = required(policy, seed, request["case"])
    if set(need) != set(logits):
        raise ValueError("Unexpected player readouts")
    values = {k: c.old.raw.values(k.replace("fixed-", "league-"), [logits[k]], 1) for k in need}
    estimate = estimates(request, coefficients, transitions)
    indices = c.legal([word])
    base = np.take_along_axis(values["base"][:, :64], indices, axis=1)

    def correction(key):
        raw = np.take_along_axis(values[key], indices, axis=1)
        delta = c.old.difference(raw, base)
        return network.c.correction(delta, estimate["prior"], True)[0][0]

    if policy == "base":
        z = base[0].astype(np.float64)
    else:
        names = [k for k in need if k != "base" and not k.startswith("tester-")]
        z = np.mean([correction(k) for k in names], axis=0)
    i = int(z.argmax())
    j = int(estimate["prior"][0].argmax())
    if policy != "base" and estimate["prior"][0, j] - estimate["prior"][0, i] > p.SCALE:
        raise ValueError("Correction outside the registered range")
    tooth, cut = g.action(word, i)
    move = dict(
        player=policy,
        seed=seed,
        choice=i,
        tooth=tooth,
        cut=cut,
        word=g.edits(word)[1 + i],
        tied=int((z == z[i]).sum()),
        scores=z.tolist(),
        prior_choice=j,
        estimates={
            k: (estimate[k][0] / p.SCALE).tolist() for k in ("prior", "hazard", "neighbors")
        },
    )
    if policy == "league":
        label = c.a.label(seed, "tester")
        delta = c.old.difference(values[label], values["base"][:, 64:])[0]
        k = int(delta.argmax())
        move["tester"] = dict(
            player=label, choice=k, condition=g.CONDITIONS[k], scores=delta.tolist()
        )
    if policy == "fixed":
        k = games.one.CONDITION
        move["tester"] = dict(player="constant", choice=k, condition=g.CONDITIONS[k])
    return dict(request=request, prompt=request["prompt"], decision=move)


def select(logits, policy, seed, case):
    def key(k):
        if k == "base":
            return k
        return k.split("-")[1] if policy == "fixed" else "new-" + k

    return {k: logits[key(k)] for k in required(policy, seed, case)}


def reserved(db, index=0, case="observed"):
    games.number(index)
    row = next(islice(games.observations(db), index, index + 1))
    if case == "shifted":
        j = (index + 1) % games.N
        flags = next(islice(games.observations(db), j, j + 1))["passed"]
    else:
        flags = row["passed"]
    return question(row["draft"], flags, case)


def recorded(db, index=0, policy="ensemble", seed=None, *, case="observed"):
    """No candidate measurements, grades, decision table, checkpoints or network needed."""
    required(policy, seed, case)
    request = reserved(db, index, case)
    data = games.readout(db, index, case="fixed" if policy == "fixed" else case)
    if data["prompt"] != request["prompt"]:
        raise ValueError("Wrong observed prompt")
    values = select(data["logits"], policy, seed, case)
    return dict(
        index=index,
        **describe(
            request, policy, seed, values, games.previous.local_rule(db), games.transition_table(db)
        ),
    )
