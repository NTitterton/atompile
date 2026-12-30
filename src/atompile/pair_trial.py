"""Spend one contact simulation to challenge a known two-tooth incumbent.

The order of the first 697 words depends only on the draft. Order the last
432 by tooth, clockwise distance and the local cost ranks of the new cuts.
Only unpenalized individual observations may enter the superposition.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from . import tooth_combinations as q

c, game = q.c, q.game
KNOWN = 697
ACTIONS = 432
WORDS = tuple(map(str, range(10, 37))) + tuple("01234567")
TEMP, FLOOR, SCALE = 75, -10, 150
BASELINES = ("additive", "nearest", "median")
FIRST, D, A, B = np.indices((16, 3, 3, 3)).reshape(4, ACTIONS)
SECOND = (FIRST + 1 + D) % 16


@lru_cache(maxsize=16)
def catalog(draft):
    """Fixed order for comparing words on the same physical register."""
    start = q.digits(draft)
    sites = np.arange(16)
    others = np.array([[k for k in range(4) if k != v] for v in start])
    words = np.tile(start, (KNOWN + ACTIONS, 1))
    words[1:49][np.arange(48), sites.repeat(3)] = others.flatten()
    row = 49
    for i, j in combinations(range(16), 2):
        if 4 <= j - i <= 12:
            words[row : row + 9, i] = np.repeat(others[i], 3)
            words[row : row + 9, j] = np.tile(others[j], 3)
            row += 9
    if row != KNOWN:
        raise ValueError("Wrong number of separated pairs")
    trials = words[KNOWN:]
    trials[np.arange(ACTIONS), FIRST] = others[FIRST, A]
    trials[np.arange(ACTIONS), SECOND] = others[SECOND, B]
    words.flags.writeable = False
    return words


def order(probe):
    """Map the 432 actions in prompt rank order to the physical catalog."""
    all_cuts = probe.order
    start = probe.start[:, None]
    ranks = all_cuts[all_cuts != start].reshape(16, 3)
    ids = ranks - (ranks > start)
    column = (3 * FIRST + D) * 9 + 3 * ids[FIRST, A] + ids[SECOND, B]
    return ranks, column


def choose(values, words):
    """Minimize worst cost, then sum, then integer drawing."""
    if (
        values.ndim != 2
        or values.shape != (len(words), 8)
        or values.dtype != np.int64
        or not len(words)
        or words.shape != (len(values), 16)
    ):
        raise ValueError("One drawing per eight-load row required")
    return int(np.lexsort((words @ q.WEIGHTS, values.sum(1), values.max(1)))[0])


def guess(probe, blocked):
    """Exact over the first 697. Estimate the rest, applying balance once."""
    words = catalog(probe.draft)
    invalid = np.array([key in blocked for key in (words @ q.WEIGHTS).tolist()])
    return probe.add(words) + probe.fine * invalid[:, None], invalid


def corrected(base, deltas, phases):
    """Transfer interaction terms at fixed physical digits, in integer ticks."""
    if (
        type(phases) is not int
        or phases not in (1, 2)
        or base.shape != (ACTIONS, 8)
        or base.dtype != np.int64
        or deltas.dtype != np.int64
        or deltas.shape != (7 if phases == 1 else 8, ACTIONS, 8)
    ):
        raise ValueError("Use one same-register training neighbor per eligible placement")
    ordered = np.sort(deltas, axis=0)
    # 7 eligible neighbors and one phase during leave-one-site-out diagnostics,
    # 8 neighbors and two phases at test. No rounding for even counts.
    median = ordered[3] if phases == 1 else ordered[3] + ordered[4]
    return dict(additive=base, nearest=base + phases * deltas[0], median=base + median)


def gains(values, incumbent):
    """Twice the improvement credited to a designer for every tester choice."""
    if (
        values.ndim != 3
        or values.shape[1:] != (ACTIONS, 8)
        or values.dtype != np.int64
        or incumbent.shape != (len(values),)
        or incumbent.dtype != np.int64
    ):
        raise ValueError("Expected an incumbent peak and 432 measurements per request")
    margin = incumbent[:, None, None] - values
    gain = np.maximum(0, margin.min(2, keepdims=True))
    return gain + np.minimum(2 * gain, np.maximum(0, margin))


def prior(peak, phases):
    if (
        type(phases) is not int
        or phases not in (1, 2)
        or peak.ndim != 2
        or peak.shape[1] != ACTIONS
        or peak.dtype != np.int64
    ):
        raise ValueError("Predicted peak required for every proposal")
    gap = peak - peak.min(1, keepdims=True)
    return np.maximum(-gap / (TEMP * phases * c.DENOM), FLOOR)


def best(logits, values, words):
    """A residual tie preserves the additive ordering by sum and word."""
    if (
        logits.shape != (ACTIONS,)
        or not np.isfinite(logits).all()
        or values.shape != (ACTIONS, 8)
        or words.shape != (ACTIONS, 16)
    ):
        raise ValueError("Expected all finite proposal scores")
    return int(np.lexsort((words @ q.WEIGHTS, values.sum(1), values.max(1), -logits))[0])


def prompt(req, probe, predicted):
    """Summarize the best additive challenge from each starting position."""
    if predicted.shape != (KNOWN + ACTIONS, 8) or predicted.dtype != np.int64:
        raise ValueError("Need 1,129 additive estimates")
    ranks, cols = order(probe)
    words = catalog(probe.draft)
    peak = predicted[:KNOWN].max(1).min()
    codes = []
    for r, idx in zip(ranks, cols.reshape(16, 27) + KNOWN, strict=True):
        choice = choose(predicted[idx], words[idx])
        delta = int(peak - predicted[idx[choice]].max())
        value = min(999, abs(delta) // (10 * probe.denom))
        sign = "+" if delta >= 0 else "-"
        codes.append(f"{''.join(map(str, r))}/{10 + choice}{sign}{value}")
    return "\n".join(
        [
            f"S8/H16. One trial to reduce worst squared torque error. Current best ~{int(peak) // probe.denom}. Spacing {req.span}, axial {req.axial} milliangstrom, register {req.register}.",
            f"Loads 0-7 alternate +/- at {req.first} to {req.first + 75} step 25 pN nm. T seeks least gain.",
            f"Draft {probe.draft}. Change two cuts. Each tooth lists alternative cuts best mean first, then best pair code and predicted gain in tens from adding single effects. Nearby cuts interact.",
            " ".join(codes),
            "Select one start i and code 10+9d+3a+b. Set i to alternative a and i+1+d modulo 16 to b. All d,a,b in 0..2. Then choose T.",
        ]
    )


def neighbors(request, training, *, leave_out):
    """One matching band per eligible shaft displacement, same register only."""
    closest = {}
    here = request.span, request.axial
    for i, row in enumerate(training):
        key = row.span, row.axial
        if row.register != request.register or (leave_out and key == here):
            continue
        cost = request.distance(row), i
        if key not in closest or cost < closest[key]:
            closest[key] = cost
    return [i for _, i in sorted(closest.values())]


def controls(request, probe, blocked, library):
    """Return the 697-way incumbent and the three single-trial decisions."""
    training, drafts, residual = library
    rows = neighbors(request, training, leave_out=probe.phases == 1)
    if any(drafts[j] != probe.draft for j in rows):
        raise ValueError("Different draft at transfer source")
    pred, _ = guess(probe, blocked)
    words = catalog(probe.draft)
    incumbent = choose(pred[:KNOWN], words[:KNOWN])
    options = corrected(pred[KNOWN:], residual[rows], probe.phases)
    _, index = order(probe)
    inverse = np.argsort(index)
    actions = {k: int(inverse[choose(v, words[KNOWN:])]) for k, v in options.items()}
    return incumbent, actions


def direct(panel, words):
    """Use every angle's sorted physical scope directly, in blocks of drawings."""
    if (
        words.shape != (KNOWN + ACTIONS, 16)
        or words.dtype.kind not in "iu"
        or words.min() < 0
        or words.max() > 3
    ):
        raise ValueError("Expected 1,129 legal cut words")
    n = len(words)
    count = panel.ticks.shape[1]
    totals = np.zeros((3, n, count), dtype=np.int64)
    offsets = np.zeros((n, c.ANGLES), dtype=np.int64)
    row = 0
    for j, sites in enumerate(panel.sites):
        for i in sites:
            offsets[:, j] *= 4
            offsets[:, j] += words[:, i].astype(np.int64)
        offsets[:, j] += row
        row += 4 ** len(sites)
    if row != len(panel.ticks):
        raise ValueError("Inconsistent signed response table")
    for start in range(0, n, 64):
        take = slice(start, start + 64)
        ticks = panel.ticks[offsets[take]]
        missed = ticks < -c.MAX
        clipped = ((ticks < -c.CLIP) | (ticks > c.CLIP)) & ~missed
        absolute = np.where(missed, c.MISS, np.clip(ticks, -c.CLIP, c.CLIP)).astype(np.int64)
        totals[0, take] = np.einsum("ijk,ijk->ik", absolute, absolute)
        totals[1, take] = missed.sum(1)
        totals[2, take] = clipped.sum(1)
    return totals


def score_band(probe, blocked, windows, direct_sums, j):
    """Cross-check without sharing window indices or a squaring routine."""
    seq = catalog(probe.draft)
    exact = q.observed(c.band(windows, j), seq)
    tick, missed, clipped = [c.band(m.T, j).T for m in direct_sums]
    if not np.array_equal(exact, tick):
        raise ValueError("Costs disagree with signed angles")
    estimates, illegal = guess(probe, blocked)
    actual = exact + probe.fine * illegal[:, None]
    if not np.array_equal(estimates[:KNOWN], actual[:KNOWN]):
        raise ValueError("Initial observations or distant identity disagree")
    return actual, illegal, missed, clipped
