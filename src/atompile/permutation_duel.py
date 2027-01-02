"""Translate either player's digit scores to marker and physical order."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, localcontext

import numpy as np

from . import brake_duel as original
from . import cut_permutations as m

c, r, p, d = m.ballot, m.r, m.p, m.d
POLICIES = c.TEAMS
KEYS = c.PLAYERS[1:]


def required(policy, seed, role="designer"):
    if (
        policy not in POLICIES
        or role not in p.ROLES
        or seed is not None
        and (type(seed) is not int or seed not in p.SEEDS or policy == "base")
    ):
        raise ValueError("Choose a supported role, policy and optional seed")
    if policy == "base":
        return ("base",)
    arm, stage = policy.split("-")
    seeds = p.SEEDS if seed is None else (seed,)
    return ("base", *(c.key(f"{role}-{stage}-{i}", arm) for i in seeds))


def group(i, view="shuffled"):
    m.ident("test", i)
    if view not in r.VIEWS:
        raise ValueError("Choose a registered list")
    j, block, ix = original.group("test", i)
    return 2 * r.VIEWS.index(view) + j, block, ix


def choose(drawing, policy, seed, values, role="designer", *, view="shuffled", i=0):
    group(i, view)
    cuts, openings = r.orders("test", view)[i]
    d.holes(drawing)
    names = required(policy, seed, role)
    if set(values) != set(names) or any(
        not isinstance(v, np.ndarray)
        or v.shape != (32,)
        or v.dtype != np.float32
        or not np.isfinite(v).all()
        or np.max(np.abs(v)) > 1e4
        for v in values.values()
    ):
        raise ValueError("Expected one binary32 digit pair at each marker")
    base = values["base"]
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = ROUND_HALF_EVEN
        if policy == "base":
            dist = c.baseline.rounded(c.baseline.probabilities(base, None))
        else:
            members = [c.baseline.probabilities(values[k], base) for k in names[1:]]
            dist = c.baseline.rounded([sum(v) / len(members) for v in zip(*members, strict=True)])
    index = c.baseline.winner(dist)
    mapping = cuts if role == "designer" else openings
    physical = mapping[index]
    dist_physical = [dist[mapping.index(j)] for j in range(16)]
    result = dict(
        drawing=drawing,
        policy=policy,
        seed=seed,
        scale=p.SCALE,
        role=role,
        view=view,
        mapping_row=i,
        order=list(mapping),
        marker=index,
        probabilities=dist,
        physical=physical,
        physical_probabilities=dist_physical,
    )
    if role == "designer":
        code = d.ACTIONS[physical]
        return dict(**result, answer=code, completed=d.complete(drawing, code))
    return dict(**result, opening=physical)


def check(result, filed, i):
    view, role, model = result["view"], result["role"], result["policy"]
    group(i, view)
    if result["mapping_row"] != i or (
        result["seed"] is None and result["physical"] != filed["choices"][view][role][model][i]
    ):
        raise ValueError("Filed decision and replay disagree")
