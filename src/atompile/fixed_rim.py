"""Choose one set of sixteen cuts for many shaft placements and torques.

Costs are integer sums of squared signed-error ticks on one or two grids.
The gear cannot change after the tester chooses a placement, load or sign.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from . import pattern_costs as c

g = c.game
PERIODS = c.ring.PERIODS
FLAT = tuple(str(k) * 16 for k in range(4))
END = 4**16
HEAD = np.arange(64)[:, None]
TAIL = np.arange(64)[None, :]
SLOTS = np.arange(16)
CAP = 2 * c.ANGLES * c.MISS**2


def period(word):
    g.read(word)
    return next(p for p in PERIODS if word == word[:p] * (16 // p))


def validate(terms):
    if (
        not isinstance(terms, np.ndarray)
        or terms.dtype != np.int64
        or terms.ndim != 3
        or not 1 <= len(terms) <= 64 * 38
        or terms.shape[1:] != (16, 256)
        or terms.min() < 0
        or terms.max() > CAP
        or (terms.max(-1).sum(-1) > CAP).any()
    ):
        raise ValueError("Expected one or two angular grids per signed load")


def costs(terms, word):
    """One energy-independent torque cost per signed setting."""
    return terms[:, SLOTS, c.selected(word)].sum(1)


def backward(terms):
    """Read teeth 15 to 0. The reversed window starting at i ends at original tooth 15-i."""
    index = c.LETTERS @ np.array([1, 4, 16, 64])
    return terms[:, (12 - SLOTS) % 16][:, :, index]


def finish(terms):
    """Lower bounds, exact for each signed setting considered individually.

    A node holds the first three cuts and the three most recent cuts.
    After choosing all 16 teeth, three windows still close the seam. At
    depth n the first n-3 window costs have already been included.
    """
    edge = (TAIL << 6) | HEAD
    last = sum(terms[:, i, (edge >> shift) & 255] for i, shift in ((13, 4), (14, 2), (15, 0)))
    suffix = {16: last}
    for n in range(15, 2, -1):
        # Four children per tail. The oldest two bits leave the next tail.
        possible = suffix[n + 1][:, :, np.arange(256) % 64] + terms[:, None, n - 3, :]
        suffix[n] = possible.reshape(len(terms), 64, 64, 4).min(-1)
    return suffix


def supports(terms):
    """Also bound the maximum by the rounded-up mean for pairs of settings."""
    core = terms[:32]
    pairs = list(combinations(range(min(len(core), 8)), 2))
    sides = [core, *[(core[i] + core[j])[None] for i, j in pairs]]
    return np.concatenate(sides), len(core)


def path(sides, suffix, k, reverse):
    h = int(suffix[3][k].diagonal().argmin())
    word = h
    for depth in range(3, 16):
        start = (word & 63) * 4
        children = np.arange(start, start + 4)
        price = sides[k, depth - 3, children] + suffix[depth + 1][k, h, children % 64]
        word = word * 4 + int(price.argmin())
    design = g.name(word)
    return design[::-1] if reverse else design


def batches(terms, codes):
    """Read full turns without materializing a (gear, setting, 16) tensor."""
    ends = (codes << 6) | (codes >> 26)
    totals = np.zeros((len(terms), len(codes)), dtype=np.int64)
    for i in range(16):
        totals += terms[:, i, (ends >> (30 - 2 * i)) & 255]
    return totals.max(0)


def allowed(codes, rejected):
    # A sentinel one past the last drawing makes every insertion point readable.
    return rejected[np.searchsorted(rejected, codes)] != codes


def pick(terms, codes, rejected, best):
    valid = codes[allowed(codes, rejected)]
    for i in range(0, len(valid), 512):
        batch = valid[i : i + 512]
        worst = batches(terms, batch)
        score = worst.min()
        code = batch[worst == score].min()
        best = min(best, (int(score), int(code)))
    return best


@lru_cache(maxsize=4)
def repeated(p):
    if p not in PERIODS[:-1] or type(p) is not int:
        raise ValueError("Expected period 1, 2, 4 or 8")
    words = np.arange(4**p, dtype=np.int64) * ((END - 1) // (4**p - 1))
    words.flags.writeable = False
    return words


def seed(terms, rejected, hints, sides, suffix, reverse):
    # Improve only the upper bound. A later exhaustive pass proves the answer.
    initial = set((*FLAT, *hints))
    initial.update(path(sides, suffix, i, reverse) for i in range(len(sides)))
    offered = np.array([g.read(w) for w in initial], dtype=np.int64)
    best = pick(terms, offered, rejected, (CAP + 1, END))
    if best[1] == END:
        return best
    for _ in range(16):
        shifts = 2 * SLOTS[:, None]
        changes = (best[1] & ~(3 << shifts)) | (np.arange(4) << shifts)
        next_best = pick(terms, changes.ravel(), rejected, best)
        if next_best == best:
            break
        best = next_best
    return best


def full(terms, rejected, hints, reverse):
    """Check all 4**16 choices by retaining only prefixes that might improve the incumbent."""
    sides, n = supports(backward(terms) if reverse else terms)
    suffix = finish(sides)
    best = seed(terms, rejected, hints, sides, suffix, reverse)
    coverage = 0
    powers = 4 ** np.arange(16, dtype=np.int64)

    def visit(depth, heads, tails, codes, spent):
        nonlocal coverage, best
        if depth == 16:
            best = pick(terms, codes, rejected, best)
            coverage += len(codes)
            return
        bounds = spent + suffix[depth][:, heads, tails]
        low = bounds[:n].max(0)
        if n < len(sides):
            low = np.maximum(low, (bounds[n:].max(0) + 1) // 2)
        # Codes are in physical order with zeros wherever a cut is still free.
        keep = np.flatnonzero((low < best[0]) | ((low == best[0]) & (codes < best[1])))
        coverage += (len(codes) - len(keep)) * 4 ** (16 - depth)
        for j in range(0, len(keep), 256):
            indices = keep[j : j + 256].repeat(4)
            digit = np.arange(len(indices), dtype=np.int64) % 4
            edge = 4 * tails[indices] + digit
            here = spent[:, indices] + sides[:, depth - 3, edge]
            child = codes[indices] + digit * powers[depth if reverse else 15 - depth]
            visit(depth + 1, heads[indices], edge % 64, child, here)

    first = np.arange(64, dtype=np.int64)
    codes = first << 26 if not reverse else ((first & 3) << 4) | (first & 12) | (first >> 4)
    visit(3, first, first, codes, np.zeros((len(sides), 64), dtype=np.int64))
    if coverage != END:
        raise ValueError("Incomplete ring traversal")
    return best


def solve(terms, blocked, p, hints=(), *, reverse=False):
    """Minimize maximum loss and then physical word, skipping unbalanced assemblies."""
    validate(terms)
    if type(p) is not int or p not in PERIODS or type(reverse) is not bool:
        raise ValueError("Invalid tooth repetition or traversal")
    if any(type(k) is not int or k < 0 or k >= END for k in blocked):
        raise ValueError("Malformed balance exclusion")
    rejected = np.array([*sorted(blocked), END], dtype=np.int64)
    if p == 16:
        best = full(terms, rejected, hints, reverse)
    else:
        rows = repeated(p)
        best = pick(terms, rows[::-1] if reverse else rows, rejected, (CAP + 1, END))
    if best[1] == END:
        raise ValueError("No balanced drawing in this class")
    word = g.name(best[1])
    if g.read(word) in blocked or p % period(word) or best[0] != int(costs(terms, word).max()):
        raise ValueError("Different answer on direct replay")
    return word, best[0]


def minimax(terms, blocked, p, *, reverse=False):
    """Find a short list of real tester moves certifying the answer over the entire grid."""
    validate(terms)
    active = [int(costs(terms, FLAT[0]).argmax())]
    path = []
    while len(active) <= len(terms):
        word, lower = solve(terms[active], blocked, p, [s["word"] for s in path], reverse=reverse)
        actual = costs(terms, word)
        worst = int(actual.argmax())
        upper = int(actual[worst])
        path.append(dict(added=active[-1], word=word, lower=lower, worst=worst, upper=upper))
        if lower == upper:
            return dict(word=word, cost=upper, period=period(word), path=path)
        if upper < lower or worst in active:
            raise ValueError("Inconsistent signed load bound")
        active.append(worst)
    raise ValueError("Incomplete search")
