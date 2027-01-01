"""Choose a support and challenge the choice using a matched four-repair menu.

The model sees path features, never identifiers, outcomes or the other wheel.
Each probability is a policy weight, not the probability of a physical pass.
"""

from __future__ import annotations

import numpy as np

from . import support_repairs as m

p, c = m.p, m.g
game = c.game
POLICIES = ("base", *p.STAGES)
SEEDS = p.SEEDS
VIEWS = len(p.SHIFTS)
FIELDS = ("removed", "menu")
TEST = 160
CONTEXTS = c.sizes(TEST)


def request(obj):
    """Accept a proposed menu in physical order, using the two local path indexes."""
    if (
        type(obj) is not dict
        or set(obj) != set(FIELDS)
        or any(type(obj[k]) is not list or any(type(i) is not int for i in obj[k]) for k in FIELDS)
    ):
        raise ValueError("Supply just the removed and menu integer lists")
    cuts, menu = obj["removed"], obj["menu"]
    if (
        len(cuts) != 5
        or cuts != sorted(set(cuts))
        or not 0 <= cuts[0] <= cuts[-1] < 20
        or len(menu) != 4
        or len(set(menu)) != 4
        or not 0 <= min(menu) <= max(menu) < 77
    ):
        raise ValueError("Use five ordered cut IDs and four distinct restoration IDs")
    return {"removed": cuts[:], "menu": menu[:]}


def expand(features, obj):
    """Validate edit identities and mass. A new draft still needs geometry checks."""
    row = request(obj)
    if p.stamp(features) != p.SOURCE:
        raise ValueError("Expected the Move 42 path bank")
    for k in row["menu"]:
        p.inventory.paths(features, [*row["removed"], k])
    return dict(**row, inputs=p.inputs(features, row["removed"], row["menu"]))


def required(policy, seed):
    if policy not in POLICIES or (
        seed is not None and (type(seed) is not int or seed not in SEEDS or policy == "base")
    ):
        raise ValueError("Choose a support model and optional trained seed")
    seeds = () if policy == "base" else SEEDS if seed is None else (seed,)
    return ["base", *(f"{role}-{policy}-{s}" for s in seeds for role in c.ROLES)]


def index(i):
    if type(i) is not int or not 0 <= i < TEST:
        raise ValueError("Use a wheel index from 0 through 159")
    return i


def location(i):
    """Readout block, then start offset of the four orders within that block."""
    pos = index(i) * VIEWS
    return (0, pos) if pos < CONTEXTS[0] else (1, pos - CONTEXTS[0])


def choose(raw, i, policy, seed):
    block, start = location(i)
    enc = CONTEXTS[block]
    result = {}
    for key in required(policy, seed):
        v = raw[key]
        if v.shape != (enc, m.WIDTH):
            raise ValueError("Different readout block length")
        result[key] = v[start : start + VIEWS]
    return result


def describe(row, policy, seed, logits):
    keys = required(policy, seed)
    obj = request({k: row[k] for k in FIELDS})
    if set(logits) != set(keys) or any(
        not isinstance(a, np.ndarray)
        or a.shape != (VIEWS, m.WIDTH)
        or a.dtype != np.float32
        or not np.isfinite(a).all()
        for a in logits.values()
    ):
        raise ValueError("Expected four complete finite readouts per player")
    neutral = logits["base"]
    prior = game.presentations(game.inputs([row]))

    def merge(logp):
        return game.physical(np.exp(logp)).mean(axis=1)[0]

    if policy == "base":
        raw = neutral.astype(np.float64)
        design = merge(game.logsoft(raw[:, :4]))
        challenge = merge(game.logsoft(raw[:, 4:].reshape(-1, 4, 4)))
    else:
        probs = []
        for s in SEEDS if seed is None else (seed,):
            name = f"{policy}-{s}"
            both = np.column_stack(
                (logits["design-" + name][:, :4], logits["challenge-" + name][:, 4:])
            )
            a, b = game.policies(both, neutral, prior)
            probs.append((merge(a), merge(b)))
        design, challenge = (np.mean(z, axis=0) for z in zip(*probs, strict=True))

    site = c.pick(row, design)
    axes = c.axes(challenge[None])[0]
    i = obj["menu"].index(site)
    return dict(
        request=obj,
        policy=policy,
        seed=seed,
        restoration=site,
        option=m.LETTERS[i],
        selected_axis=axes[i],
        sector_pair=p.AXES[axes[i]],
        diameter=axes,
        repair_probabilities=design.tolist(),
        challenge_probabilities=challenge.tolist(),
    )


def recorded(db, i=0, policy="league", seed=None):
    """Use only the test inputs and raw scores. No force or spring labels required."""
    index(i)
    order = required(policy, seed)
    rows = list(m.inputs(db))
    if len(rows) != TEST or rows[i]["id"] != f"test-{i // 2:03d}-{i % 2}":
        raise ValueError("Unexpected question order")
    scores = {k: [] for k in order}
    for row in m.joined.rows(db, "readouts", "test"):
        key = row["player"]
        if row["id"] == i and key in scores:
            values = scores[key]
            if len(values) >= VIEWS or row["shift"] != p.SHIFTS[len(values)]:
                raise ValueError("Duplicate or displaced presentation")
            values.append(row["logits"])
    logits = {k: np.asarray(v, dtype=np.float32) for k, v in scores.items()}
    return dict(index=i, **describe(rows[i], policy, seed, logits))
