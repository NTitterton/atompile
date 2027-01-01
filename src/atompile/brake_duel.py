"""Decode two-cut actions from raw GPT-OSS-120B marker readouts. CPU only."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, localcontext

import numpy as np

from . import brake_choices as c
from . import five_brakes as m

p, d = m.p, m.d
POLICIES = ("base", *p.STAGES)


def required(policy, seed):
    if (
        policy not in POLICIES
        or seed is not None
        and (type(seed) is not int or seed not in p.SEEDS or policy == "base")
    ):
        raise ValueError("Choose base or a training phase and optionally one registered seed")
    seeds = () if policy == "base" else p.SEEDS if seed is None else (seed,)
    return ("base", *(f"{role}-{policy}-{i}" for i in seeds for role in p.ROLES))


def group(split, i):
    m.prompt.ident(split, i)
    for j, q in enumerate(p.sections(split)):
        if q.start <= i < q.stop:
            left = (i - q.start) // p.GROUP * p.GROUP
            return j, slice(left, min(left + p.GROUP, q.stop - q.start)), i - q.start - left
    raise ValueError("Unknown prompt group")


def padding(drawing, training):
    """One new request uses a single full batch with fixed, distinct companions."""
    d.holes(drawing)
    if len(training) != p.TRAIN or len(set(training)) != p.TRAIN:
        raise ValueError("Need the published training list")
    rest = [w for w in training[: p.GROUP] if w != drawing]
    for w in rest:
        d.holes(w)
    return [drawing, *rest[: p.GROUP - 1]]


def choose(drawing, policy, seed, values):
    d.holes(drawing)
    names = required(policy, seed)
    if set(values) != set(names) or any(
        not isinstance(x, np.ndarray)
        or x.dtype != np.float32
        or x.shape != (32,)
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) > 1e4
        for x in values.values()
    ):
        raise ValueError(
            "Expected 16 pairs of digit scores for every selected adapter and the base"
        )
    result = dict(drawing=drawing, policy=policy, seed=seed, scale=p.SCALE)
    neutral = values["base"]
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = ROUND_HALF_EVEN
        for pos, role in enumerate(p.ROLES):
            if policy == "base":
                if role == "inspector":
                    continue
                probs = c.rounded(c.probabilities(neutral, None))
            else:
                votes = [c.probabilities(values[k], neutral) for k in names[pos + 1 :: 2]]
                probs = c.rounded([sum(q) / len(votes) for q in zip(*votes, strict=True)])
            peak = c.winner(probs)
            row = dict(probabilities=probs, marker=peak)
            if role == "designer":
                code = d.ACTIONS[peak]
                row.update(answer=code, completed=d.complete(drawing, code))
            else:
                row.update(opening=peak)
            result[role] = row
    return result


def check(result, choices, split, i):
    """Compare a replay to the public forecast, without reading motion outcomes."""
    m.prompt.ident(split, i)
    policy, seed = result["policy"], result["seed"]
    required(policy, seed)
    if split == "train":
        return
    name = policy if seed is None else f"{policy}-{seed}"
    for role in p.ROLES:
        if policy == "base" and role == "inspector":
            continue
        row = result[role]
        design = role == "designer"
        final = row["answer"] if design else row["opening"]
        table = "votes" if design else "challenges"
        if (
            choices["probabilities"][split][role][name][i] != row["probabilities"]
            or choices[table][split][name][i] != final
        ):
            raise ValueError("Decision differs from the public submission")
