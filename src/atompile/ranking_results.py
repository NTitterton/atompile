"""Public Sectors scoring with matched seeds and matched parent drawings."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import ranking_choices as c

a = c.prior
g = c.game
BRANCHES = ("once", "refresh")
GROUPS = tuple(f"{b}.{s}" for b in BRANCHES for s in a.ORIGINS)
CONTRASTS = (
    ("plain.league", "original.league"),
    ("ranked.league", "original.league"),
    ("ranked.league", "plain.league"),
    *(
        (f"{v}.league", other)
        for v in c.VIEWS
        for other in (
            f"{v}.direct",
            f"{v}.supervised",
            f"{v}.base",
            "ridge",
            "ordinal",
            "net",
            "random",
        )
    ),
    ("ordinal", "ridge"),
    ("ridge", "net"),
)


def inputs(obs, training, doc, data):
    if any(set(x) != set(c.VIEWS) for x in (doc["views"], data, doc["duplicates"])):
        raise ValueError("Missing presentation")
    n = len(obs)
    if not n or doc["controls"] != c.controls(obs, training):
        raise ValueError("Incorrect controls")
    ids = {key: a.indices(x, n, 6)[None] for key, x in doc["controls"].items()}
    ids["random"] = np.broadcast_to(np.arange(6)[:, None], (6, n))
    players = {}
    for view in c.VIEWS:
        if c.duplicates(obs, view) != doc["duplicates"][view]:
            raise ValueError("Different repeated prompts")
        row = players[view] = c.policies(view, obs, data[view], doc["views"][view])
        for key, answers in a.asks(row[0], n).items():
            ids[view + "." + key] = answers
    return ids, players


def attackers(model, passed):
    chosen, probabilities = model
    result = a.reliability(chosen, chosen, probabilities, passed)
    # There is one tester per view. Comparing a tester to itself adds no evidence.
    for item in result.values():
        item.pop("same")
    return result


def aliasing(obs, doc, data, passed, utility, ppm):
    """Report cases where different drawings share the full one-edit request."""
    result = {}
    for v in c.rank.VIEWS:
        z = c.project(v, obs, data[v])
        out = []
        for same in doc["duplicates"][v]:
            i, j = np.asarray(same).T
            location = np.array([c.rank.ordering(obs[row]).index(col) for row, col in same])
            targets = passed[i, j]
            spread = {m: float(np.ptp(z[m][i, location].astype(float))) for m in c.DESIGNERS}
            out.append(
                dict(
                    entries=same,
                    disagree=int(np.ptp(targets, axis=0).sum()),
                    pass_bits=targets.tolist(),
                    score=utility[i, j].tolist(),
                    change_ppm=ppm[i, j].tolist(),
                    designer_spread=spread,
                )
            )
        result[v] = out
    return result


def grades(rows, matrices, training, doc, data):
    n = len(rows)
    if not n or n != len(matrices) or len({row["id"] for row in rows}) != n:
        raise ValueError("Different set of drawings")
    groups = [f"{r['branch']}.{r['seed']}" for r in rows]
    if set(groups) != set(GROUPS):
        raise ValueError("Missing search group")
    obs = [g.observe(r) for r in rows]
    ids, players = inputs(obs, training, doc, data)
    panels = {}
    for shifted in (False, True):
        ppm = np.stack([g.changes(x, shifted) for x in matrices])
        for cutoff in a.LEVELS:
            passed = np.stack([g.outcomes(x, shifted, cutoff) for x in matrices])
            utility = np.stack([g.score(bits) for bits in passed])
            tags = {**ids, "oracle": utility.argmax(1)[None]}
            series, table = {}, {}
            for method, selection in tags.items():
                table[method], series[method] = a.stats(selection, passed, ppm, utility)
            contrasts = {
                left + " minus " + right: a.difference(series[left], series[right], groups)
                for left, right in CONTRASTS
            }
            between = {v: attackers(players[v], passed) for v in c.VIEWS}
            panel = dict(
                criteria_ppm=cutoff,
                rotated=shifted,
                attainable=int((utility.max(1) == 1).sum()),
                zero=int((utility.max(1) == 0).sum()),
                informative=int((np.ptp(utility, axis=1) > 0).sum()),
                results=table,
                contrasts=contrasts,
                tester=between,
            )
            if not shifted and cutoff == g.TARGET:
                panel["aliases"] = aliasing(obs, doc, data, passed, utility, ppm)
            panels[("shift." if shifted else "main.") + str(cutoff)] = panel
    return dict(
        count=n,
        groups=dict(sorted(Counter(groups).items())),
        primary=panels["main.2000"]["contrasts"]["plain.league minus original.league"],
        panels=panels,
    )
