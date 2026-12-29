"""Count indexed designs below a torque-error threshold without simulating more sites.

Every local term must have both signed responses for every assignment.
One loss unit is the square of a thousandth of a pN nm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import tooth_patterns as ring


def compact(factors):
    """Combine equal scopes. Validate the largest possible integer sum first."""
    totals = {}
    bound = 0
    for term in factors:
        if not isinstance(term, ring.Factor) or any(m for m, _ in term.costs):
            raise ValueError("Requires a complete stationary table")
        bound += max(v for _, v in term.costs)
        if bound >= 2**62:
            raise ValueError("Loss may overflow")
        sums = totals.setdefault(term.sites, np.zeros(len(term.costs), dtype=np.int64))
        sums += np.array([v for _, v in term.costs], dtype=np.int64)
    if not totals:
        raise ValueError("Missing tables")
    return totals


def patterns(ids):
    x = np.asarray(ids)
    if x.ndim != 1 or x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x >= 4**16):
        raise ValueError("Invalid pattern numbers")
    return ((x.astype(np.int64)[:, None] >> np.arange(30, -1, -2)) & 3).astype(np.int8)


def checked(seq):
    if (
        seq.ndim != 2
        or seq.shape[1] != 16
        or seq.dtype.kind not in "iu"
        or np.any(seq > 3)
        or np.any(seq < 0)
    ):
        raise ValueError("Expected sixteen codes")


def losses(terms, seq):
    """Evaluate a batch of base-four strings in the original tooth order."""
    checked(seq)
    out = np.zeros(len(seq), dtype=np.int64)
    for scope, table in terms.items():
        idx = np.zeros(len(seq), dtype=np.int64)
        for site in scope:
            idx *= 4
            idx += seq[:, site]
        out += table[idx]
    return out


def periods(seq):
    checked(seq)
    values = np.full(len(seq), 16, dtype=np.int64)
    for k in (8, 4, 2, 1):
        values[(seq[:, :-k] == seq[:, k:]).all(1)] = k
    return values


@dataclass(frozen=True)
class Groups:
    boundary: np.ndarray
    costs: np.ndarray


def groups(side, cross, inside):
    """Sort the 4**8 contributions by boundary digits then by partial loss."""
    outer = sorted(side & set().union(*cross))
    inner = sorted(side - set(outer))
    if len(side) != 8 or len(outer) > 4:
        raise ValueError("More than four boundary teeth on one side")
    seq = np.zeros((4**8, 16), dtype=np.int8)
    seq[:, outer + inner] = patterns(np.arange(len(seq)))[:, -8:]
    costs = losses(inside, seq).reshape(4 ** len(outer), -1)
    boundary = np.zeros((len(costs), 16), dtype=np.int8)
    boundary[:, outer] = seq[:: 4 ** len(inner), outer]
    return Groups(boundary, np.sort(costs, axis=1))


def split(terms, start):
    """Factor the loss as L[i, a] + R[j, b] + C[i, j].

    Boundary assignments i and j determine every crossing term, while a
    and b cover the remaining positions on each arc.
    """
    if type(start) is not int or not 0 <= start < 16:
        raise ValueError("Unexpected partition")
    first = {(i + start) % 16 for i in range(8)}
    other = set(range(16)) - first
    left, right, cross = {}, {}, {}
    for scope, table in terms.items():
        block = left if first.issuperset(scope) else right if other.issuperset(scope) else cross
        block[scope] = table
    a, b = groups(first, cross, left), groups(other, cross, right)
    keys = (a.boundary[:, None, :] + b.boundary[None, :, :]).reshape(-1, 16)
    shared = losses(cross, keys).reshape(len(a.costs), len(b.costs))
    if a.costs.size * b.costs.size != 4**16:
        raise ValueError("Unexpected pattern counts")
    return a.costs, b.costs, shared


def below(parts, limits):
    """Exact counts with loss strictly below each integer limit."""
    a, b, c = parts
    if any(type(v) is not int or not 0 <= v <= 2**62 for v in limits):
        raise ValueError("Out of range threshold")
    targets = np.array(limits, dtype=np.int64)
    counts = np.zeros_like(targets)
    if a.shape[1] > b.shape[1]:
        a, b, c = b, a, c.T
    for j, vals in enumerate(b):
        left = a + c[:, j, None]
        for i, cut in enumerate(targets):
            # Count all and none without inspecting the interior of either group.
            whole = left[:, -1] + vals[-1] < cut
            some = (left[:, 0] + vals[0] < cut) & ~whole
            counts[i] += int(whole.sum()) * left.shape[1] * len(vals)
            if some.any():
                counts[i] += np.searchsorted(vals, cut - left[some], side="left").sum(
                    dtype=np.int64
                )
    return counts.tolist()


def tally(parts, limits, rejected):
    banned = np.asarray(rejected)
    if banned.ndim != 1 or banned.dtype.kind not in "iu" or np.any(banned < 0):
        raise ValueError("Expected excluded losses")
    result = below(parts, limits)
    return [
        dict(below=n, excluded=k, eligible=n - k)
        for n, k in zip(result, np.searchsorted(np.sort(banned), limits).tolist(), strict=True)
    ]


def deviations(terms, key):
    """Effect of exactly one changed tooth, including either end of the ring."""
    base = ring.digits(key)
    x = np.tile(base, (64, 1))
    x[np.arange(64), np.repeat(np.arange(16), 4)] = np.arange(64) % 4
    v = losses(terms, x).reshape(16, 4)
    if len(set(v[range(16), base])) != 1:
        raise ValueError("Inconsistent reference score")
    return v.tolist()
