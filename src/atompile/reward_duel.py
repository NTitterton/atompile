"""Query the two reward conditions, two opponent schedules and two parent designers."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, localcontext

import numpy as np

from . import brake_duel as original
from . import reward_pairs as m

c, r, p, d = m.ballot, m.r, m.p, m.d
POLICIES = ("base", *c.MODEL)
PARENTS = ("supervised", "league")
KEYS = tuple(
    f"{role}-{policy}-{seed}"
    for seed in p.SEEDS
    for policy in c.MODEL
    for role in (p.ROLES if policy in r.LAYERS else ("designer",))
)


def required(policy, seed, role="designer"):
    if (
        policy not in POLICIES
        or role not in p.ROLES
        or role == "inspector"
        and policy not in r.LAYERS
        or seed is not None
        and (type(seed) is not int or seed not in p.SEEDS or policy == "base")
    ):
        raise ValueError("Choose a supported role, policy and optional seed")
    seeds = () if policy == "base" else p.SEEDS if seed is None else (seed,)
    return ("base", *(f"{role}-{policy}-{i}" for i in seeds))


def group(i):
    m.ident("test", i)
    return original.group("test", i)


def choose(drawing, policy, seed, values, role="designer"):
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
            dist = c.decoder.rounded(c.decoder.probabilities(base, None))
        else:
            members = [c.decoder.probabilities(values[k], base) for k in names[1:]]
            dist = c.decoder.rounded([sum(v) / len(members) for v in zip(*members, strict=True)])
    index = c.decoder.winner(dist)
    result = dict(
        drawing=drawing,
        policy=policy,
        seed=seed,
        scale=p.SCALE,
        role=role,
        probabilities=dist,
        marker=index,
    )
    if role == "designer":
        code = d.ACTIONS[index]
        return dict(**result, answer=code, completed=d.complete(drawing, code))
    return dict(**result, opening=index)


def check(result, filed, i):
    group(i)
    if result["role"] != "designer":
        raise ValueError("Inspectors have no filed forecast on this panel")
    policy = result["policy"]
    if (
        result["seed"] is None
        and policy != "base"
        and (
            result["probabilities"] != filed["policies"][policy][i]
            or result["answer"] != filed["choices"][policy][i]
        )
    ):
        raise ValueError("Filed designer and replay disagree")
