"""Make an edit from a 16-digit word, observed starts and a GPT-OSS residual."""

from __future__ import annotations

from itertools import islice

import numpy as np

from . import neighbor_games as games
from . import start_actions as previous

g, c, s = games.g, games.m, games.s
SEEDS = c.SEEDS
POLICIES = previous.POLICIES
observed, question, required = previous.observed, previous.question, previous.required
MODEL = c.panel.model


def estimate(word, coefficients):
    fitted = MODEL.Prior(MODEL.LOCAL, tuple(coefficients))
    return fitted.scores([word])[0].astype(np.float64) / MODEL.SCALE


def contribution(word, target, coefficients):
    """Group the signed difference by affected tooth or pair, prior to the neural correction."""
    if target not in g.edits(word)[1:]:
        raise ValueError("Expected a single legal replacement")
    old, new = MODEL.design([word, target])
    delta = new - old
    pieces = {}
    for k, row in enumerate(games.coefficients(coefficients)):
        if delta[k]:
            key = (row["tooth"], row["other"])
            pieces[key] = pieces.get(key, 0) + int(delta[k]) * row["weight"]
    return [
        dict(tooth=tooth, other=other, change=change / MODEL.SCALE)
        for (tooth, other), change in pieces.items()
    ]


def reserved(db, index=0):
    row = games.ask(db, index)
    return question(row["draft"], row["passed"])


def describe(request, policy, seed, logits, coefficients):
    """Build the 48 legal scores. Keep the prior separate from the bounded correction."""
    word = observed(request)["draft"]
    key = previous.name(policy, seed)
    prior = estimate(word, coefficients)
    indices = c.old.inputs([word])
    values = {k: c.old.raw.values(k, [logits[k]], 1) for k in required(policy, seed)}
    base = np.take_along_axis(values["base"][:, :64], indices, axis=1)

    def restrict(k):
        actual = np.take_along_axis(values[k], indices, axis=1)
        offset = np.tanh(c.old.difference(actual, base).astype(np.float64))
        return 2 * prior + offset

    if key == "ensemble":
        scores = np.stack([c.a.logp(restrict(c.a.label(i, "league"))) for i in SEEDS]).mean(0)
        player = "corrected-league"
    elif key == "base":
        scores = base
        player = "base"
    else:
        scores = restrict(key)
        player = "corrected-" + key
    i = int(scores[0].argmax())
    tooth, cut = g.action(word, i)
    move = dict(
        player=player,
        choice=i,
        word=g.edits(word)[i + 1],
        tooth=tooth,
        cut=cut,
        tied=int((scores[0] == scores[0, i]).sum()),
        scores=scores[0].tolist(),
        geometric_choice=int(prior.argmax()),
        terms=contribution(word, g.edits(word)[i + 1], coefficients),
        estimated_changes=prior.tolist(),
    )
    if policy == "league":
        other = c.a.label(seed, "tester")
        row = c.old.difference(values[other], values["base"][:, 64:])
        j = int(row[0].argmax())
        move["tester"] = dict(
            player="corrected-" + other, choice=j, condition=g.CONDITIONS[j], scores=row[0].tolist()
        )
    return dict(request=request, prompt=request["prompt"], decision=move)


def recorded(db, index=0, policy="league", seed=SEEDS[0], *, case="observed"):
    """Read prompts, actions and fit coefficients. No alternatives or grades are needed."""
    if case not in c.CASES:
        raise ValueError("Unknown report source")
    request = reserved(db, index)
    if case == "swapped":
        request = question(request["draft"], reserved(db, (index + 1) % games.N)["passed"])
    width = len(games.SEATS)
    items = list(
        islice(games.joined.rows(db, "decisions", case), index * width, (index + 1) * width)
    )
    if [r["player"] for r in items] != list(games.SEATS) or any(
        r["id"] != games.number(index) for r in items
    ):
        raise ValueError("Different decision rows")
    values = {r["player"]: r["logits"] for r in items}
    # The archive also has original-model controls. Only the new adapters correct the prior.
    raw = {k: values[k if k == "base" else "corrected-" + k] for k in required(policy, seed)}
    out = describe(request, policy, seed, raw, games.local_rule(db))
    return previous.match(out, {r["player"]: r for r in items})
