"""Check the smallest possible peak loss between two alternate tooth patterns.

At the chosen load mixture both endpoints are optimal. A move changes at
most k teeth. Bounding every drawing that shares a particular set of three
cuts gives a lower bound on every path, even paths editing the other teeth.
"""

from __future__ import annotations

import heapq
import math
from fractions import Fraction
from itertools import product

from . import tooth_directions as t

q = t.q
SOURCE = "0011110033111111"
TARGET = "0011110100111111"
SITES = (7, 8, 9)
SHARE = Fraction(1547169667729, 2789970326107)
PLUS = SHARE.numerator
MINUS = SHARE.denominator - PLUS
BASE = PLUS * 120959888714719 + MINUS * 123886643081231
DENOM = q.SIZE * SHARE.denominator * q.cost.TICKS**2


def rms(cost):
    if type(cost) is not int or cost < 0:
        raise ValueError("Expected nonnegative weighted loss")
    return math.sqrt(cost / DENOM)


def step(cap):
    if type(cap) is not int or cap not in (1, 2, 3):
        raise ValueError("Expected one, two or three tooth edits per move")
    return cap


def distance(x, y):
    return sum(a != b for a, b in zip(x, y, strict=True))


def local(word):
    q.game.read(word)
    return "".join(word[i] for i in SITES)


def place(code):
    if type(code) is not str or len(code) != 3 or set(code) - set("0123"):
        raise ValueError("Expected three local digits")
    return SOURCE[: SITES[0]] + code + SOURCE[SITES[-1] + 1 :]


def hybrids():
    return sorted(
        "".join(x)
        for x in product(*(sorted(set(pair)) for pair in zip(SOURCE, TARGET, strict=True)))
    )


def value(task, word):
    detail = t.evaluate(task, word)
    if detail["combined"]["misses"]:
        raise ValueError("All signs must be resolved")
    pos, neg = (detail[k]["squared_ticks"] for k in ("positive", "negative"))
    return dict(word=word, positive=pos, negative=neg, weighted=PLUS * pos + MINUS * neg)


def score(task, path, cap):
    step(cap)
    if not isinstance(path, (list, tuple)) or not path or path[0] != SOURCE or path[-1] != TARGET:
        raise ValueError("Start and end at the specified drawings")
    for word in path:
        q.game.read(word)
    widths = [distance(a, b) for a, b in zip(path, path[1:], strict=False)]
    if any(k > cap or k == 0 for k in widths):
        raise ValueError("Each move must change at least one tooth, within the cap")
    values = {}
    for word in path:
        if word not in values:
            values[word] = value(task, word)
    losses = [values[word]["weighted"] for word in path]
    if min(losses) != BASE or losses[0] != BASE or losses[-1] != BASE:
        raise ValueError("Inconsistent endpoint losses")
    cost = max(losses)
    return dict(
        cap=cap,
        moves=len(widths),
        widths=widths,
        path=list(path),
        costs=losses,
        worst=cost,
        extra=cost - BASE,
        peak_rms=rms(cost),
        rise=rms(cost) - rms(BASE),
    )


def terms(rows):
    if not rows:
        raise ValueError("Need signed contacts")
    return q.compress(
        q.ring.Factor(
            tuple(row["teeth"]),
            tuple((0, PLUS * p * p + MINUS * m * m) for p, m in zip(*row["ticks"], strict=True)),
        )
        for row in rows
    )


def restricted(factors, blocked, code, reverse):
    # Disobeying this artificial constraint costs one miss. All physical
    # readings are resolved, so a feasible assignment always ranks first.
    i = q.game.integer(code, 64)
    lock = q.ring.Factor(SITES, tuple((int(k != i), 0) for k in range(64)))
    item = q.optimize([*factors, lock], 16, blocked, reverse)
    if item["misses"] or int(local(item["word"]), 4) != code:
        raise ValueError("No eligible minimum for this triple")
    return item


def paths(costs, cap, first, last):
    """Dijkstra search with the largest visited cost as the path weight."""
    step(cap)
    if (
        first not in costs
        or last not in costs
        or any(
            type(k) is not str or len(k) != len(first) or type(v) is not int or v < 0
            for k, v in costs.items()
        )
    ):
        raise ValueError("Invalid node costs")
    todo = [(costs[first], 0, (first,))]
    visited = set()
    while todo:
        peak, moves, path = heapq.heappop(todo)
        here = path[-1]
        if here == last:
            return peak, list(path)
        if here in visited:
            continue
        visited.add(here)
        for key, loss in costs.items():
            if key not in visited and distance(key, here) <= cap:
                heapq.heappush(todo, (max(peak, loss), moves + 1, (*path, key)))
    raise ValueError("Disconnected end points")


def reachable(costs, cap, first, peak):
    """A cut certificate from the subgraph strictly below the claimed minimum peak."""
    step(cap)
    nodes = set()
    fringe = {first}
    while fringe:
        here = fringe.pop()
        if costs[here] < peak and here not in nodes:
            nodes.add(here)
            fringe.update(z for z in costs if z not in nodes and distance(z, here) <= cap)
    return sorted(nodes)


def prove(task, reverse=False):
    rows, blocked = task
    factors = terms(rows)
    minima = {}
    for code in range(64):
        item = restricted(factors, blocked, code, reverse)
        witness = value(task, item["word"])
        if witness["weighted"] != item["squared_ticks"]:
            raise ValueError("Conditional optimum disagrees with direct lookup")
        minima[local(item["word"])] = dict(**witness, skipped=item["skipped"])
    lower = {k: v["weighted"] for k, v in minima.items()}
    upper = {word: value(task, word) for word in hybrids()}
    confirmed = {}
    for cap in (1, 2, 3):
        start, goal = local(SOURCE), local(TARGET)
        low, projected = paths(lower, cap, start, goal)
        cut = reachable(lower, cap, start, low)
        high, route = paths({k: v["weighted"] for k, v in upper.items()}, cap, SOURCE, TARGET)
        actual = score(task, route, cap)
        if goal in cut or low != high or actual["worst"] != high:
            raise ValueError("Bounds did not meet")
        confirmed[str(cap)] = dict(**actual, projected=projected, lower=low, below=cut)
    return dict(
        source=SOURCE,
        target=TARGET,
        positive=[PLUS, SHARE.denominator],
        base=BASE,
        rms=rms(BASE),
        denominator=DENOM,
        sites=list(SITES),
        minima=minima,
        hybrids=upper,
        proofs=confirmed,
    )
