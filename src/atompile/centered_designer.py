"""Recreate one centered GPT-OSS decision, with the right history for each attempt."""

from __future__ import annotations

import numpy as np

from . import neighbor_policy as prior
from . import repair_paths as games

order = games.order
s, g, c = games.s, games.g, order.m
SEEDS = order.SEEDS
POLICIES = prior.POLICIES
observed, question, required = prior.observed, prior.question, prior.required
ALL = "f" * 12


def available(mask):
    if (
        type(mask) is not str
        or len(mask) != 12
        or set(mask) - set("0123456789abcdef")
        or not int(mask, 16)
    ):
        raise ValueError("Use a 12-digit lower-case mask with at least one available action")
    return [j for j in range(g.ACTIONS) if int(mask, 16) & (1 << j)]


def describe(request, policy, seed, logits, coefficients, *, eligible=ALL):
    """Normalize over legal edits before excluding previously attempted drawings."""
    w = observed(request)["draft"]
    key = prior.previous.name(policy, seed)
    open_actions = available(eligible)
    model = prior.MODEL
    base_rule = model.Prior(model.LOCAL, tuple(coefficients))
    estimate = base_rule.scores([w])
    indices = c.legal([w])
    values = {k: c.old.raw.values(k, [logits[k]], 1) for k in required(policy, seed)}
    frozen = np.take_along_axis(values["base"][:, :64], indices, axis=1)

    def centered(label):
        actual = np.take_along_axis(values[label], indices, axis=1)
        delta = c.old.difference(actual, frozen)
        return order.c.correction(delta, estimate, True)[0]

    if key == "base":
        score = frozen[0].astype(np.float64)
    elif key == "ensemble":
        score = np.stack([centered(c.a.label(i, "league")) for i in SEEDS]).mean(0)[0]
    else:
        score = centered(key)[0]
    j = max(open_actions, key=lambda k: score[k])
    tooth, cut = g.action(w, j)
    target = g.edits(w)[1 + j]
    move = dict(
        player=key,
        choice=j,
        tooth=tooth,
        cut=cut,
        word=target,
        tied=sum(int(score[i] == score[j]) for i in open_actions),
        scores=score.tolist(),
        unrestricted=int(score.argmax()),
        geometric_choice=max(open_actions, key=lambda k: estimate[0, k]),
        estimated_changes=(estimate[0] / model.SCALE).tolist(),
        terms=prior.contribution(w, target, coefficients),
    )
    if policy == "league":
        name = c.a.label(seed, "tester")
        deltas = c.old.difference(values[name], values["base"][:, 64:])
        i = int(deltas[0].argmax())
        move["tester"] = dict(
            player=name, choice=i, condition=g.CONDITIONS[i], scores=deltas[0].tolist()
        )
    return dict(request=request, prompt=request["prompt"], eligible=eligible, decision=move)


def select(scores, policy, seed):
    return {k: scores[k if k == "base" else "new-" + k] for k in required(policy, seed)}


def reserved(db, index=0, turn=1, path="league"):
    row = games.before(db, index, turn, path)
    request = question(row["current"], row["passed"])
    if request["prompt"] != row["prompt"]:
        raise ValueError("Changed input report")
    return request, row


def recorded(db, index=0, policy="ensemble", seed=None, *, turn=1, path="league"):
    """Read the opening and only the model batch when this drawing first appeared."""
    request, context = reserved(db, index, turn, path)
    logits = select(games.readout(db, context), policy, seed)
    out = describe(
        request, policy, seed, logits, games.previous.local_rule(db), eligible=context["eligible"]
    )
    return dict(
        index=index, turn=turn, path=path, source=context["source"], offset=context["offset"], **out
    )
