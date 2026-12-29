"""Full and reduced stiffness calculations for a legal inventory of exchanges.

A failed child remains in the table. An inconsistent direct comparison,
missing parent, corrupted inventory or failed repeat invalidates the job.
"""

from __future__ import annotations

import hashlib

import numpy as np

from atompile import exchange_panels as table

from . import chain_pairs as g
from . import chain_response as cr
from . import sector_answers as earlier

c, q = g.c, g.q
TOLERANCE = 2e-8
ROUNDING = 1e-4
NUMERICAL = ("Unrestrained mode", "Unbalanced sector solution", "Nonfinite initial solution")


def relative(x, y):
    left, right = np.asarray(x), np.asarray(y)
    if (
        left.shape != right.shape
        or left.shape != (16,)
        or not (
            np.isfinite(left).all()
            and np.isfinite(right).all()
            and (left > 0).all()
            and (right > 0).all()
        )
    ):
        raise ValueError("Invalid stiffness comparison")
    err = float(np.max(np.abs(left / right - 1)))
    if err > TOLERANCE:
        raise ValueError(f"Rebuilt response changed by {err}")
    return err


def change(values, parent):
    delta = (np.asarray(values) / parent - 1) * 1e6
    if not np.isfinite(delta).all() or (delta < -1e6).any() or (delta >= table.MAX - 1).any():
        raise ValueError("Unsupported ppm range")
    return delta


def borderline(deltas):
    return np.flatnonzero((np.abs(np.remainder(deltas, 1) - 0.5) <= ROUNDING).any(axis=1)).tolist()


def solve(parent, indices):
    """Rebuild bonds and forces from the updated deletion set and earlier fixtures."""
    part = earlier.drawing(indices, c.stamp(indices), parent["pair_mDa"], parent["counts"])
    result = cr.sectors.measure(part)
    if result["direct"] != parent["counts"][2] or result["second"] <= 0:
        raise ValueError("Changed spring count")
    return result


def scores(point):
    return np.asarray(point["stiffness_A2"], dtype=np.float64)


def controls(parent, row, moves, previous):
    """Recalculate one drawn control plus all eligible earlier training options."""
    lookup = {m: k for k, m in enumerate(moves)}
    prior = {}
    for index, item in enumerate(parent["options"]):
        m = q.edit(item)
        if m in lookup:
            prior[lookup[m]] = previous["points"][index + 1]
    # Pick an extra control outside the known six whenever possible.
    offer = next(
        (
            i
            for i in sorted(
                range(len(moves)),
                key=lambda n: q.fingerprint([g.api.SEED, row["parent"], "direct", n]),
            )
            if i not in prior
        ),
        0,
    )
    return prior, offer


def reduced(ids, moves, baseline):
    hints = dict()
    try:
        transfer = cr.Transfer(ids)
    except (np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
        hints["rebuild"] = type(exc).__name__
        return None, hints
    hints["parent_error"] = relative(1 / transfer.base, baseline)
    try:
        values, audit = transfer.paired(moves)
    except (np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
        hints["rebuild"] = type(exc).__name__
        return None, hints
    if not np.isfinite(values).all() or values.shape != (len(moves), 16) or not (values > 0).all():
        raise ValueError("Invalid condensed result")
    return values, dict(hints, **audit)


def observe(parent, row, *, previous=None, required=None):
    """One training request with its old controls, or a sealed test request."""
    if (
        (previous is None) == (required is None)
        or row["parent"] != parent["carbon_sha256"]
        or row["id"] != parent["id"]
        or not row["pairs"]
    ):
        raise ValueError("Expected one complete request")
    g.api.check(row)
    ids = np.asarray(parent["body_carbons"])
    if c.stamp(ids) != row["parent"]:
        raise ValueError("Changed starting inventory")
    initial = solve(parent, ids)
    baseline = scores(initial)
    moves = g.moves(row)
    n = len(moves)
    errors = [0.0]
    if previous is not None:
        original = earlier.validate(parent, previous)
        errors.append(relative(original[0], baseline))
        comparing, spot = controls(parent, row, moves, previous)
        direct = set(comparing) | {spot}
    else:
        if (
            not isinstance(required, list)
            or not required
            or not all(type(i) is int and 0 <= i < n for i in required)
            or sorted(set(required)) != required
        ):
            raise ValueError("Invalid locked action set")
        comparing = {}
        direct = set(required)
    values, info = reduced(ids, moves, baseline)
    all_direct = values is None
    if all_direct:
        delta = np.zeros((n, 16))
        direct.update(range(n))
        close = []
    else:
        delta = change(values, baseline)
        close = borderline(delta)
        direct.update(close)
    # Earlier training controls include an unusually compliant body.
    # Compare every action when the rebuilt parent's initial work error
    # before iterative refinement exceeds the final work tolerance.
    sensitive = bool(initial["checks"]["initial_work"] > 1e-9)
    if sensitive:
        direct.update(range(n))
    failures = {}
    checked = {}
    changes = []

    def recalculate(i):
        indices = moves[i].indices(ids)
        key = c.stamp(indices)
        try:
            point = solve(parent, indices)
        except ValueError as exc:
            if str(exc) not in NUMERICAL or i in comparing:
                raise
            failures[i] = str(exc)
            checked[i] = q.fingerprint([key, str(exc)])
            delta[i] = table.FAILED
            return
        if initial["hub"] != point["hub"] or initial["rim"] != point["rim"]:
            raise ValueError("Changed fixture")
        actual = scores(point)
        if i in comparing:
            if key != comparing[i]["carbon_sha256"]:
                raise ValueError("Wrong previous option")
            errors.append(relative(actual, scores(comparing[i])))
        if not all_direct:
            errors.append(relative(values[i], actual))
        new = change(actual, baseline)
        if not all_direct and np.any(np.rint(delta[i]) != np.rint(new)):
            changes.append(i)
        delta[i] = new
        checked[i] = q.fingerprint([key, point])

    for i in sorted(direct):
        recalculate(i)
    while True:
        result = np.rint(delta).astype(np.int64)
        table.validate(result, n)
        if previous is not None:
            break
        # If a leading answer failed a full check, verify its replacement.
        more = sorted(set(table.best(result)).difference(checked))
        if not more:
            break
        for i in more:
            recalculate(i)
    statuses = [[i, failures[i]] for i in sorted(failures)]
    details = dict(
        id=parent["id"],
        parent=row["parent"],
        moves=n,
        transfer=info,
        starting=initial,
        rebuilt=sorted(checked),
        repeated_controls=sorted(comparing),
        checks=q.fingerprint(sorted(checked.items())),
        max_relative_error=max(errors),
        near_rounding=close,
        revised=sorted(changes),
        sensitive=sensitive,
        failed=statuses,
        raw=hashlib.sha256(memoryview(result.astype("<i8", copy=False))).hexdigest(),
    )
    return details, result
