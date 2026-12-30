"""Exact two-direction tooth choices on the finest Angular Resolution table."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from . import angular_resolution as q
from . import tooth_counts as tc

MIXES = {"equal": (50, 50), "balanced": (40, 60), "any": (0, 100)}
CAP = 500_000
REFERENCE = "0" * 16


def signed(rows):
    """Collapse per-angle terms separately. An invalid seat invalidates this reduction."""
    both = tc.compact(q.matrices(rows))
    positive = {k: np.zeros_like(v) for k, v in both.items()}
    for row in rows:
        x = np.asarray(row["ticks"][0], dtype=np.int64)
        positive[tuple(row["teeth"])] += x * x
    return both, positive


@dataclass(frozen=True)
class Arc:
    sites: np.ndarray
    ids: np.ndarray
    losses: np.ndarray


def arc(side, cross, inside):
    border = sorted(side & set().union(*cross))
    if len(side) != 8 or len(border) > 4:
        raise ValueError("Unexpected rim separation")
    free = sorted(side - set(border))
    seq = np.zeros((4**8, 16), dtype=np.int8)
    seq[:, border + free] = tc.patterns(np.arange(len(seq)))[:, -8:]
    ids = (seq.astype(np.int64) @ (4 ** np.arange(15, -1, -1))).reshape(4 ** len(border), -1)
    boundary = seq[:: 4 ** len(free)]
    values = tc.losses(inside, seq).reshape(ids.shape)
    order = np.argsort(values, axis=1, kind="stable")
    return Arc(boundary, np.take_along_axis(ids, order, 1), np.take_along_axis(values, order, 1))


def pairs(terms, start, cutoff):
    """Return every ID scoring at most cutoff, including exact ties and blocked IDs."""
    if (
        type(start) is not int
        or not 0 <= start < 16
        or type(cutoff) is not int
        or not 0 <= cutoff < 2**62
    ):
        raise ValueError("Unexpected partition or score")
    left = {(start + i) % 16 for i in range(8)}
    right = set(range(16)) - left
    a, b, cross = {}, {}, {}
    for s, table in terms.items():
        (a if left.issuperset(s) else b if right.issuperset(s) else cross)[s] = table
    x, y = arc(left, cross, a), arc(right, cross, b)
    out = []
    size = 0
    for j, vals in enumerate(y.losses):
        extra = tc.losses(cross, x.sites + y.sites[j])
        possible = x.losses[:, 0] + extra + vals[0] <= cutoff
        for i in np.flatnonzero(possible):
            take = np.searchsorted(vals, cutoff - extra[i] - x.losses[i], side="right")
            size += int(take.sum())
            if size > CAP:
                raise ValueError("Too many competitive assignments for enumeration")
            for k in np.flatnonzero(take):
                out.append(x.ids[i, k] + y.ids[j, : take[k]])
    if not size:
        return np.empty(0, dtype=np.int64)
    values = np.sort(np.concatenate(out))
    if len(values) != size or np.any(np.diff(values) <= 0):
        raise ValueError("Duplicated pattern")
    return values


def ratio(pair, reference, percent):
    if (
        type(percent) is not int
        or not 0 <= percent <= 100
        or any(
            len(v) != 2 or any(type(n) is not int or n < 0 for n in v) for v in (pair, reference)
        )
        or 0 in reference
    ):
        raise ValueError("Expected nonnegative paired losses and positive reference")

    def mix(v):
        return percent * v[0] + (100 - percent) * v[1]

    return Fraction(mix(pair), mix(reference))


def fractions(pair, reference, ends):
    return tuple(ratio(pair, reference, p) for p in ends)


def candidate(key, losses, base, ends):
    pair = losses[key]
    r = fractions(pair, base, ends)
    return dict(
        word=q.game.name(key),
        squared_ticks=list(pair),
        ratios=[[v.numerator, v.denominator] for v in r],
        improves=max(r) < 1,
    )


def decision(records):
    """Use the repeated reference as a feasible zero-change answer at every mixture."""
    losses = {}
    for item in records:
        if (
            len(item) != 4
            or type(item[3]) is not bool
            or any(type(v) is not int or v < 0 for v in item[:3])
            or item[0] >= 4**16
            or item[0] in losses
        ):
            raise ValueError("Invalid candidate record")
        losses[item[0]] = tuple(item[1:3]) if item[3] else None
    base = losses.get(0)
    if not base or min(base) <= 0:
        raise ValueError("Missing repeated reference or zero loss")
    valid = {i: p for i, p in losses.items() if p is not None}
    if any(sum(p) > sum(base) for p in valid.values()):
        raise ValueError("Candidate outside search")
    options = [k for k in valid if k != 0]
    if not options:
        raise ValueError("No distinct challenger")
    leaders = {}
    for label, ends in MIXES.items():

        def rank(k, endpoints=ends):
            return (max(fractions(valid[k], base, endpoints)), sum(valid[k]), k)

        challenger = min(options, key=rank)
        champion = min(0, challenger, key=rank)
        leaders[label] = dict(
            winner=q.game.name(champion),
            challenger=candidate(challenger, valid, base, ends),
            improved=sum(max(fractions(valid[k], base, ends)) < 1 for k in options),
        )
    directions = {"++": 0, "+-": 0, "-+": 0, "--": 0, "ties": 0}
    for k in options:
        p = valid[k]
        case = (
            "ties"
            if any(x == y for x, y in zip(p, base, strict=True))
            else "".join("+" if x < y else "-" for x, y in zip(p, base, strict=True))
        )
        directions[case] += 1
    return dict(
        count=len(losses),
        blocked=len(losses) - len(valid),
        eligible=len(valid),
        tied=sum(sum(p) == sum(base) for p in valid.values()),
        signs=directions,
        reference=list(base),
        leaders=leaders,
    )


def search(rows, blocked, start):
    both, positive = signed(rows)
    ref = int(tc.losses(both, tc.patterns(np.array([0])))[0])
    keys = pairs(both, start, ref)
    seq = tc.patterns(keys)
    total = tc.losses(both, seq)
    plus = tc.losses(positive, seq)
    if np.any(plus > total) or np.any(total > ref):
        raise ValueError("Different local losses")
    counts = tc.below(tc.split(both, (start + 3) % 16), [ref, ref + 1])
    if counts != [int((total < ref).sum()), len(keys)]:
        raise ValueError("Independent counts disagree")
    records = [
        [int(k), int(p), int(t - p), int(k) not in blocked]
        for k, p, t in zip(keys, plus, total, strict=True)
    ]
    return records, decision(records)
