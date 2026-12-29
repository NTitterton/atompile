"""Read one column per physical cut from either layout before choosing a design."""

from __future__ import annotations

import numpy as np

from . import pattern_choices as p
from . import tooth_combinations as q

N = len(q.TEST)
a = p.a
MAKERS = tuple(f"{order}/{k}" for order in q.ORDERS for k in a.DESIGNERS)
TESTERS = tuple(f"{order}/{k}" for order in q.ORDERS for k in a.TESTERS)
ENTRIES = (*q.ARMS, *MAKERS)


def physical(raw, probes, order):
    """Scatter by the probe ranking. Training uses the inverse gather."""
    n = len(probes)
    if order not in q.ORDERS or not 0 < n <= N or set(raw) != set(p.PLAYERS):
        raise ValueError("Expected complete scores for a known layout")
    if any(probe.phases != 2 for probe in probes):
        raise ValueError("Expected two-phase observations")
    ranks = np.stack([q.order(order, probe) for probe in probes])
    if (
        ranks.shape != (n, 16, 4)
        or ranks.dtype.kind not in "iu"
        or not np.all(np.sort(ranks, axis=-1) == np.arange(4))
    ):
        raise ValueError("Unrecognized cut order")
    results = {}
    for key in p.PLAYERS:
        z = p.values(key, raw[key], n)
        x = z.copy()
        if key in a.DESIGNERS:
            np.put_along_axis(
                x[:, :64].reshape(n, 16, 4), ranks, z[:, :64].reshape(n, 16, 4), axis=2
            )
        results[key] = x
    return results


def decode(raw, probes, order):
    return p.decode(physical(raw, probes, order), len(probes))


def entries(probes, rules, plays):
    """Require both layouts, every seed and the seven fixed, public controls."""
    n = len(probes)
    if not 0 < n <= N or n != len(rules) or set(plays) != set(q.ORDERS):
        raise ValueError("Missing rules or submissions")
    if any(set(item) != set(q.ARMS) for item in rules):
        raise ValueError("Incomplete control")
    submitted = {k: [r[k] for r in rules] for k in q.ARMS}
    attacks, probs = {}, {}
    for order, (note, raw) in plays.items():
        picks, rates = decode(raw, probes, order)
        if note["order"] != order or note["picks"] != picks or note["questions"] != n:
            raise ValueError("Changed submitted action")
        for src, dest in [
            (picks["designs"], submitted),
            (picks["testers"], attacks),
            (rates, probs),
        ]:
            dest.update({order + "/" + k: v for k, v in src.items()})
    if set(submitted) != set(ENTRIES) or set(attacks) != set(TESTERS) or set(probs) != set(TESTERS):
        raise ValueError("Missing players")
    for words in submitted.values():
        if len(words) != n:
            raise ValueError("Missing drawings")
        for word in words:
            q.game.read(word)
    if any(p.draft != r["draft"] for p, r in zip(probes, rules, strict=True)):
        raise ValueError("Different draft for the same installation")
    return submitted, attacks, probs
