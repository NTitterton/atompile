"""Score either view of one decision using saved or freshly computed logits."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, localcontext

import numpy as np

from . import brake_duel as original
from . import cut_contexts as m

c, o, p, d = m.ballot, m.o, m.p, m.d
POLICIES = original.POLICIES
KEYS = tuple(
    f"{role}-{phase}-{seed}-{view}"
    for view in m.VIEWS
    for seed in p.SEEDS
    for phase in p.STAGES
    for role in p.ROLES
)


def required(policy, seed, role="designer"):
    if role not in p.ROLES or (policy == "base" and role != "designer"):
        raise ValueError("Choose a supported role and policy")
    return tuple(
        k for k in original.required(policy, seed) if k == "base" or k.startswith(role + "-")
    )


def group(i):
    m.ident("test", i)
    return original.group("test", i)


def choose(drawing, policy, seed, values, role="designer", *, view="visible"):
    if view not in m.VIEWS:
        raise ValueError("Expected masked or visible context")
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
        view=view,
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
    label = result["view"] + "_" + policy
    if (
        result["seed"] is None
        and policy != "base"
        and (
            result["probabilities"] != filed["policies"][label][i]
            or result["answer"] != filed["choices"][label][i]
        )
    ):
        raise ValueError("Filed designer and replay disagree")
