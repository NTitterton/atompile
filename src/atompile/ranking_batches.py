"""Check the sensitivity of already scored edit choices to inference batching."""

from __future__ import annotations

import numpy as np

from . import ranking_choices as c

N = 335
EXACT = (117, 208, 237)
# These three parents contain all the repeats. Draw the other 29 regularly
# across the remaining 332 parents, starting and ending at their endpoints.
REST = tuple(i for i in range(N) if i not in EXACT)
SAMPLE = (*EXACT, *(REST[331 * j // 28] for j in range(29)))
CONDITIONS = (
    ("menu", "menu"),
    ("menu", "one"),
    ("one", "menu"),
    ("one", "one"),
    ("mixed", "menu"),
    ("mixed", "one"),
)


def schedule(n, mode):
    """Flattened token table locations in processing order."""
    if type(n) is not int or n < 6 or mode not in ("menu", "one", "mixed"):
        raise ValueError("Invalid batch layout")
    base = np.arange(n * 6).reshape(-1, 6)
    if mode == "mixed":
        # Change the five neighbours of every question, retaining its slot
        # in a six-row batch. A physical menu never occupies two slots.
        base = np.stack([np.roll(base[:, i], i) for i in range(6)], axis=-1)
    return base.ravel()


def repeated(obs, view):
    """Locate every repeated string in canonical order, after sampling."""
    order = [c.rank.ordering(row) for row in obs]
    return [[6 * i + order[i].index(j) for i, j in group] for group in c.duplicates(obs, view)]


def reduce(obs, view, scores):
    """Recover all actions from a compact logit table, with canonical ties."""
    z = c.project(view, obs, scores)
    order = np.asarray([c.rank.ordering(row) for row in obs])
    rows = np.arange(len(obs))
    choices = {}
    for key in c.PLAYERS:
        selection = c.reorder(z[key], z["base"], key).argmax(1)
        choices[key] = selection if key in c.TESTERS else order[rows, selection]
    return choices, z


def stats(obs, view, raw, reference, utility):
    if (
        view not in c.rank.VIEWS
        or utility.shape != (len(obs), 6)
        or not np.isfinite(utility).all()
        or not ((utility >= 0) & (utility <= 1)).all()
    ):
        raise ValueError("Invalid assignments")
    original, stored = reduce(obs, view, reference)
    now, z = reduce(obs, view, raw)
    pairs = repeated(obs, view)
    rows = np.arange(len(obs))
    actors = {}
    for name in c.PLAYERS:
        x, y = now[name], original[name]
        a = c.reorder(z[name], z["base"], name)
        b = c.reorder(stored[name], stored["base"], name)
        delta = np.abs(a.astype(float) - b.astype(float))
        actor = actors[name] = dict(
            changed=np.flatnonzero(x != y).tolist(),
            n_scores=int(delta.size),
            nonidentical=int(np.count_nonzero(delta)),
            max_delta=float(delta.max()),
            mean_delta=float(delta.mean()),
            choices=x.tolist(),
        )
        if name in c.DESIGNERS:
            wins = utility[rows, x]
            prior = utility[rows, y]
            actor.update(
                improved=int((wins > prior).sum()),
                worse=int((wins < prior).sum()),
                passes=int((wins == 1).sum()),
                score=float(wins.mean()),
                spread=[float(np.ptp(a.ravel()[locations].astype(float))) for locations in pairs],
            )
    return actors


def compare(obs, view, scenarios, reference, utility):
    expected = {f"{left}.{right}" for left, right in CONDITIONS}
    if set(scenarios) != expected or scenarios["menu.menu"] != reference:
        raise ValueError("Canonical evaluation changed or incomplete conditions")
    result = {k: stats(obs, view, scenarios[k], reference, utility) for k in sorted(expected)}
    for key in c.DESIGNERS:
        if any(result["one.one"][key]["spread"]):
            raise ValueError("Equal text produced different isolated ratings")
    return result
