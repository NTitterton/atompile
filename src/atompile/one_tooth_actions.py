"""Decode all single-change submissions from published probes and saved logits."""

from __future__ import annotations

import numpy as np

from . import one_tooth as g
from . import pattern_choices as pc

a, q = g.strategy, g.q
N = len(q.TEST)
PLAYERS = tuple(f"{mode}/{key}" for mode in g.MODES for key in pc.PLAYERS)
MAKERS = tuple(f"{mode}/{key}" for mode in g.MODES for key in a.DESIGNERS)
TESTERS = tuple(f"{mode}/{key}" for mode in g.MODES for key in a.TESTERS)
ENTRIES = (*g.BASELINES, *MAKERS)


def overlap(probe, seq):
    """Intersection of two closed radius-one balls in a 16-position alphabet."""
    if seq.shape != (49, 16) or not np.array_equal(g.drawings(probe), seq):
        raise ValueError("Invalid action table")
    changes = (seq != probe.start).sum(1)
    visible = changes <= 1
    n = int(changes[0])
    if visible.sum() != {0: 49, 1: 4, 2: 2}.get(n, 0):
        raise ValueError("Inconsistent intersection")
    return visible


def decode(raw, probes, blocked, nearest):
    n = len(probes)
    if (
        not 0 < n <= N
        or set(raw) != set(PLAYERS)
        or len(nearest) != n
        or any(p.phases != 2 for p in probes)
    ):
        raise ValueError("Expected all scores and two-phase probes")
    for k in nearest:
        q.game.integer(k, 49)
    seq = np.stack([g.drawings(p) for p in probes])
    visible = np.stack([overlap(p, s) for p, s in zip(probes, seq, strict=True)])
    est = np.stack([g.guess(p, blocked)[0] for p in probes])
    actions = dict(keep=[0] * n, additive=est.max(2).argmin(1).tolist(), nearest=list(nearest))
    loads, ties, probs = {}, {}, {}
    logits = 0
    base = None
    for mode in g.MODES:
        values = {k: pc.values(k, raw[mode + "/" + k], n) for k in pc.PLAYERS}
        neutral = values["base"]
        if base is not None and neutral.tobytes() != base.tobytes():
            raise ValueError("Different unmodified logits between the matched runs")
        base = neutral
        prior = g.prior(mode, est, 2)
        for key, score in values.items():
            label = mode + "/" + key
            logits += score.size
            if key in a.TESTERS:
                z = a.attack(score, neutral[:, 64:])
                probs[label] = np.exp(a.logp(z))
                loads[label] = z.argmax(1).tolist()
            else:
                with np.errstate(over="raise", invalid="raise"):
                    z = g.logits(score[:, :64] - neutral[:, :64], prior)
                actions[label] = z.argmax(1).tolist()
            ties[label] = int(((z == z.max(1, keepdims=True)).sum(1) > 1).sum())
    if (
        actions["plain/base"] != actions["keep"]
        or actions["guided/base"] != actions["additive"]
        or set(actions) != set(ENTRIES)
        or set(loads) != set(TESTERS)
    ):
        raise ValueError("Missing player or incorrect control")
    designs = {key: [q.encode(x) for x in seq[np.arange(n), ids]] for key, ids in actions.items()}
    repeats = {key: int(visible[np.arange(n), ids].sum()) for key, ids in actions.items()}
    return dict(
        actions=actions,
        designs=designs,
        testers=loads,
        ties=ties,
        logits=logits,
        visible=repeats,
        overlap=visible.sum(1).tolist(),
    ), probs
