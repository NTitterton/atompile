"""A practice problem with exact feedback for changes that share no contact window."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np

from . import fixed_rim as fixed

g, c = fixed.g, fixed.c
START = "0" * 16
SITES = range(16)
SCALE = c.DENOM
SINGLE = 48
DOUBLE = 1080
FAR = 648


def mutations(base, width):
    """Order by combinations of tooth numbers, then by the new digits."""
    g.read(base)
    if type(width) is not int or width not in (1, 2):
        raise ValueError("Only one- or two-site changes")
    for sites in combinations(SITES, width):
        for digits in product(*[tuple(j for j in "0123" if j != base[i]) for i in sites]):
            target = list(base)
            for i, label in zip(sites, digits, strict=True):
                target[i] = label
            yield "".join(target)


def changed(base, target):
    g.read(base)
    g.read(target)
    return [i for i in SITES if base[i] != target[i]]


def distance(i, j):
    d = abs(g.integer(i, 16) - g.integer(j, 16))
    return min(d, 16 - d)


def components(base, target):
    """Construct both one-site neighbors and check each belongs to a different window."""
    sites = changed(base, target)
    if len(sites) != 2:
        raise ValueError("Expected a double change")
    i, j = sites
    return (
        base[:i] + target[i] + base[i + 1 :],
        base[:j] + target[j] + base[j + 1 :],
        distance(i, j) >= 4,
    )


def probes(base, singles):
    raw = np.asarray(singles)
    if (
        raw.ndim != 2
        or raw.shape[0] != SINGLE + 1
        or raw.shape[1] < 1
        or raw.dtype.kind not in "iu"
        or int(raw.min()) < 0
        or int(raw.max()) > c.ANGLES * c.MISS**2
    ):
        raise ValueError("Need bounded training costs on one drawing and every single change")
    a = raw.astype(np.int64)
    return dict(zip([base, *mutations(base, 1)], a, strict=True))


def propose(base, singles, blocked=()):
    """Use no combined cost or structure of a known winner. Only distant pairs are safe."""
    measured = probes(base, singles)
    options = [(int(v.max()), w) for w, v in measured.items() if g.read(w) not in blocked]
    for name in mutations(base, 2):
        a, b, far = components(base, name)
        if far and g.read(name) not in blocked:
            value = measured[a] + measured[b] - measured[base]
            if value.min() < 0 or value.max() > c.ANGLES * c.MISS**2:
                raise ValueError("Invalid disjoint change estimate")
            options.append((int(value.max()), name))
    if not options or g.read(base) in blocked:
        raise ValueError("Ineligible starting gear")
    best = min(options)
    return best if best[0] < int(measured[base].max()) else (int(measured[base].max()), base)


def divide(x):
    """Round to the nearest cost unit, resolving half-integers toward positive infinity."""
    return (x + SCALE // 2) // SCALE


def rounded(singles):
    values = probes(START, singles)
    high = values[START].max()
    slack = divide(high - values[START])
    changes = np.stack(
        [divide(cost - values[START]) for key, cost in values.items() if key != START]
    )
    return np.column_stack((slack, changes.T))


def margins(values):
    """Rows are legal repairs, columns are displayed settings. Positive is better."""
    matrix = np.asarray(values)
    if (
        matrix.ndim != 2
        or matrix.shape[1] != 49
        or matrix.shape[0] < 1
        or matrix.dtype.kind not in "iu"
        or int(matrix.max()) > 36_000_000
        or int(matrix.min()) < -36_000_000
        or matrix[:, 0].min() < 0
    ):
        raise ValueError("Bad practice table")
    matrix = matrix.astype(np.int64)
    singles = list(mutations(START, 1))
    costs = dict(zip(singles, matrix[:, 1:].T, strict=True))
    words = list(singles)
    slack = matrix[:, 0]
    result = [slack - costs[name] for name in singles]
    for name in mutations(START, 2):
        a, b, far = components(START, name)
        if far:
            words.append(name)
            result.append(slack - costs[a] - costs[b])
    return words, np.stack(result)


def certificate(singles):
    """Retain a sufficient set of settings and include the old worst as a reference."""
    values = rounded(singles)
    words, whole = margins(values)
    low = whole.min(1)
    good = np.flatnonzero(low >= 2)
    if len(good) != 1 or np.count_nonzero(low <= -2) != len(words) - 1:
        raise ValueError("No unique, unambiguous two-unit solution")
    # Include the tightest setting of the passing drawing. Add the row that rules
    # out the most remaining losers. Delete redundant rows in reverse added order.
    indices = [int(np.argmax(singles[0]))]
    tight = int(whole[good[0]].argmin())
    if tight not in indices:
        indices.append(tight)
    missing = low <= -2
    missing &= (whole[:, indices] > -2).all(axis=1)
    while missing.any():
        best = int(np.count_nonzero(whole[missing] <= -2, axis=0).argmax())
        if best in indices:
            raise ValueError("Could not cover the excluded actions")
        indices.append(best)
        missing &= whole[:, best] > -2
    for j in reversed(indices.copy()):
        if j in (indices[0], tight):
            continue
        fewer = [k for k in indices if k != j]
        if (whole[low <= -2][:, fewer].min(1) <= -2).all():
            indices = fewer
    selected = sorted(indices)
    small = values[selected].tolist()
    if len(selected) < 1 or len(solve(small)) != 1:
        raise ValueError("Invalid compact test")
    return dict(indices=selected, table=small)


def solve(values):
    names, slack = margins(values)
    return [(w, int(low)) for w, low in zip(names, slack.min(1), strict=True) if low >= 2]
