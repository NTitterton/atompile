"""Exact minimum over indexed, possibly repeating rings of sixteen tooth codes.

Input factors give (misses, loss) in lexicographic assignment order, last
site varying fastest. No geometry, floating point or solver dependencies.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import product

N = 16
LETTERS = tuple(range(4))
PERIODS = (1, 2, 4, 8, 16)
Cost = tuple[int, int, int]


def digits(key: int) -> tuple[int, ...]:
    if type(key) is not int or not 0 <= key < 4**N:
        raise ValueError("Expected an unsigned 32-bit pattern")
    return tuple(key >> (2 * i) & 3 for i in reversed(range(N)))


def code(pattern) -> int:
    if len(pattern) != N or any(type(x) is not int or x not in LETTERS for x in pattern):
        raise ValueError("Expected sixteen base-four digits")
    return sum(x << (2 * i) for i, x in enumerate(reversed(pattern)))


def index(values):
    key = 0
    for x in values:
        key = key * 4 + x
    return key


def plus(a: Cost, b: Cost) -> Cost:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


@dataclass(frozen=True)
class Factor:
    sites: tuple[int, ...]
    costs: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if (
            len(self.sites) > 6
            or any(type(i) is not int or not 0 <= i < N for i in self.sites)
            or len(set(self.sites)) != len(self.sites)
            or len(self.costs) != 4 ** len(self.sites)
            or any(len(c) != 2 or any(type(v) is not int or v < 0 for v in c) for c in self.costs)
        ):
            raise ValueError("Invalid sites or costs in local torque table")

    def cost(self, seq):
        return self.costs[index(seq[i] for i in self.sites)]


def evaluate(factors, pattern) -> Cost:
    third = code(pattern)
    miss = loss = 0
    for table in factors:
        m, v = table.cost(pattern)
        miss += m
        loss += v
    return miss, loss, third


def project(factors, period):
    """Identify repeated sites and add costs on identical scopes."""
    if type(period) is not int or period not in PERIODS:
        raise ValueError("Invalid repeat period")
    grouped = {}
    for table in factors:
        residues = tuple(i % period for i in table.sites)
        scope = tuple(sorted(set(residues)))
        slots = tuple(scope.index(i) for i in residues)
        data = grouped.setdefault(scope, {})
        for variant in product(LETTERS, repeat=len(scope)):
            a, b = table.costs[index(variant[i] for i in slots)]
            data[variant] = plus(data.get(variant, (0, 0, 0)), (a, b, 0))
    # Each independent code contributes a fixed place value to the final ID.
    # This lets ties resolve correctly even if we eliminate site 0 first.
    for i in range(period):
        step = sum(4 ** (N - 1 - j) for j in range(i, N, period))
        data = grouped.setdefault((i,), {})
        for x in LETTERS:
            data[x,] = plus(data.get((x,), (0, 0, 0)), (0, 0, step * x))
    return list(grouped.items())


def minimize(projected, order, prefix=()) -> Cost:
    """Eliminate each digit once, preserving boundary terms across 15 -> 0."""
    if (
        len(order) not in PERIODS
        or set(order) != set(range(len(order)))
        or len(prefix) > len(order)
        or any(type(x) is not int or x not in LETTERS for x in prefix)
    ):
        raise ValueError("Invalid order or prefix")
    domains = [(prefix[i],) if i < len(prefix) else LETTERS for i in range(len(order))]
    active = list(projected)
    for i in order:
        incident = [(k, v) for k, v in active if i in k]
        active = [(k, v) for k, v in active if i not in k]
        border = tuple(sorted(set().union(*(k for k, _ in incident)) - {i}))
        if len(border) > 8:
            raise ValueError("Ordering exceeds local enumeration limit")
        loc = (*border, i)
        views = [(tuple(loc.index(s) for s in scope), table) for scope, table in incident]
        reduced = {}
        for assignment in product(*(domains[s] for s in loc)):
            score = (0, 0, 0)
            for positions, table in views:
                score = plus(score, table[tuple(assignment[j] for j in positions)])
            key = assignment[:-1]
            if key not in reduced or score < reduced[key]:
                reduced[key] = score
        active.append((border, reduced))
    result = (0, 0, 0)
    for sites, table in active:
        if sites:
            raise ValueError("Unresolved tooth")
        result = plus(result, table[()])
    return result


def ordered(factors, period, reverse=False):
    """Yield in strict order, expanding another level only after a rejection.

    The root solves the unconstrained problem. Removing a candidate leaves
    disjoint subproblems indexed by the first differing digit of the prefix.
    The heap contains the exact minimum in each unvisited subproblem.
    """
    factors = tuple(factors)
    projected = project(factors, period)
    order = tuple(range(period))[:: -1 if reverse else 1]
    pending = [(minimize(projected, order), ())]
    previous = None
    while pending:
        score, prefix = heapq.heappop(pending)
        seq = digits(score[2])
        if (
            seq[:period] * (N // period) != seq
            or seq[: len(prefix)] != prefix
            or score != evaluate(factors, seq)
            or (previous is not None and previous >= score)
        ):
            raise ValueError("Inconsistent solution or ordering")
        yield score
        previous = score
        for j in range(len(prefix), period):
            for other in LETTERS:
                if other != seq[j]:
                    child = (*seq[:j], other)
                    heapq.heappush(pending, (minimize(projected, order, child), child))
