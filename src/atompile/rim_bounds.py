"""Exact load-sharing limits in a fitted linear eight-sector model.

These bounds apply to the decimal response matrix, not to nonlinear motion.
The active support is a suggestion. Acceptance requires stationarity on all
loaded sectors and the correct inequality on every unused sector.
"""

from __future__ import annotations

import math
from fractions import Fraction

N = 8
PORTS = tuple(range(N))


def rational(x):
    if isinstance(x, bool) or not isinstance(x, (int, float, Fraction)) or not math.isfinite(x):
        raise ValueError("Expected a finite response")
    return Fraction(str(x))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def symmetric(matrix):
    if len(matrix) != N or any(len(row) != N for row in matrix):
        raise ValueError("Need eight columns and eight rows")
    m = [[rational(a) for a in row] for row in matrix]
    s = [[(m[i][j] + m[j][i]) / 2 for j in PORTS] for i in PORTS]
    # Positive pivots without swaps certify positive definiteness.
    work = [row[:] for row in s]
    for j in PORTS:
        if work[j][j] <= 0:
            raise ValueError("Response is not positive definite")
        for k in range(j + 1, N):
            scale = work[k][j] / work[j][j]
            work[k] = [a - scale * b for a, b in zip(work[k], work[j], strict=True)]
    return s


def linear(matrix, rhs):
    n = len(rhs)
    rows = [list(row) + [r] for row, r in zip(matrix, rhs, strict=True)]
    for j in range(n):
        k = next((i for i in range(j, n) if rows[i][j]), None)
        if k is None:
            raise ValueError("Dependent equations")
        rows[j], rows[k] = rows[k], rows[j]
        rows[j] = [x / rows[j][j] for x in rows[j]]
        for i in range(n):
            if i == j:
                continue
            factor = rows[i][j]
            rows[i] = [x - factor * y for x, y in zip(rows[i], rows[j], strict=True)]
    solution = [row[n] for row in rows]
    if [dot(row, solution) for row in matrix] != list(rhs):
        raise ValueError("Different linear solution")
    return solution


def minimum(matrix, forces, active, balanced):
    """Return exact optimum and the certificate on a proposed positive support."""
    s = symmetric(matrix)
    if (
        type(balanced) is not bool
        or len(forces) != N
        or any(len(f) != 3 or rational(f[2]) for f in forces)
    ):
        raise ValueError("Expected planar forces")
    if (
        not active
        or any(type(k) is not int or k not in PORTS for k in active)
        or sorted(set(active)) != list(active)
    ):
        raise ValueError("Wrong load support")
    b = [[Fraction(1)] * N]
    if balanced:
        b.extend([rational(f[j]) for f in forces] for j in (0, 1))
    count = len(b)
    # S w = B^T lambda on the support, B w = (1,0,0) for force balance.
    equations = [[s[i][j] for j in active] + [-r[i] for r in b] for i in active]
    equations.extend([r[j] for j in active] + [Fraction()] * count for r in b)
    totals = [Fraction(1)] + [Fraction()] * (count - 1)
    solution = linear(equations, [Fraction()] * len(active) + totals)
    multipliers = solution[len(active) :]
    w = [Fraction()] * N
    for k, x in zip(active, solution[: len(active)], strict=True):
        w[k] = x
    if any(w[k] <= 0 for k in active) or [dot(row, w) for row in b] != totals:
        raise ValueError("Infeasible shares")
    motion = [dot(row, w) for row in s]
    residual = [motion[i] - dot([r[i] for r in b], multipliers) for i in PORTS]
    value = dot(w, motion)
    if value != multipliers[0] or any(residual[i] for i in active) or min(residual) < 0:
        raise ValueError("Other directions can improve the allocation")
    return value, w, residual, multipliers


def certificate(matrix, forces, pick, balanced):
    active = pick["active"]
    value, w, residual, multipliers = minimum(matrix, forces, active, balanced)
    v = [dot(w, [rational(f[j]) for f in forces]) for j in range(2)]
    # The same weights must reach the low end of the band at the largest
    # integer load compatible with the high end.
    limit = 40000 // value
    if not 20000 <= value * limit <= 40000 < value * (limit + 1):
        raise ValueError("No integer inside the band at the optimum")
    return dict(
        active=list(active),
        shares=list(map(str, w)),
        reduced=list(map(str, residual)),
        multipliers=list(map(str, multipliers)),
        minimum_exact_mdeg=str(value),
        minimum_mdeg=float(value),
        lateral_pN=math.hypot(*map(float, v)),
        highest_integer_pN_nm=limit,
        at_limit_mdeg=float(value * limit / 1000),
        one_higher_mdeg=float(value * (limit + 1) / 1000),
    )


def limits(drawing):
    out = {}
    for name in ("small", "full"):
        matrix = drawing[name]["matrix_mdeg"]
        out[name] = {}
        for kind in ("unconstrained", "balanced"):
            pick = drawing[kind]["8"]
            out[name][kind] = certificate(matrix, drawing["net_pN"], pick, kind == "balanced")
        if Fraction(out[name]["unconstrained"]["minimum_exact_mdeg"]) > Fraction(
            out[name]["balanced"]["minimum_exact_mdeg"]
        ):
            raise ValueError("Inconsistent feasible sets")
    return out
