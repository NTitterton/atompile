"""Compare fresh, paired two-shaft integrations with both predictions and earlier controls."""

from __future__ import annotations

from itertools import product

import numpy as np

from . import indexed_motion as pilot

old = pilot.old
MOTORS = old.g.SERVICES
N = pilot.N
REFERENCE = "0" * 16


def matrix(drawings, spec, rows):
    """Read an arbitrary collection of new drawings with the original launch convention."""
    names = sorted(drawings)
    if not names or len(rows) != len(names) * len(old.PANELS) * old.POSITIONS:
        raise ValueError("Need two panels of sixteen positions per drawing")
    groups = {name: {p: {} for p in old.PANELS} for name in names}
    for key, row in zip(old.cases(names), rows, strict=True):
        step, j, name = key
        if (
            set(row) != {"key", "records"}
            or row["key"] != list(key)
            or type(row["key"][1]) is not int
        ):
            raise ValueError("Unexpected order or identity")
        launch, _, clock = old.indices(j)
        inertia = drawings[name]["moment_Da_A2"]
        for (motor, state), rec in zip(
            product(old.DRIVES, old.STARTS), row["records"], strict=True
        ):
            if (
                set(rec) != {"drive", "start", "result"}
                or rec["drive"] != motor
                or rec["start"] != state
            ):
                raise ValueError("Changed drive or start")
            raw = rec["result"]
            if (motor == "torque" or raw["status"] != "unseated") and (
                raw["span_angstrom"] != spec["span_A"]
                or raw["axial_angstrom"] != spec["axial_A"]
                or raw["clock"] != clock
            ):
                raise ValueError("Different shaft or tooth alignment")
            r = old.g.measure(
                dict(key=[step, name, 2, launch, motor, state], result=raw), spec, inertia
            )
            groups[name][step][j, motor, state] = dict(
                **r,
                status=raw["status"],
                rejected=raw["failures" if motor == "torque" else "failed"],
            )
    return groups


def matched(table):
    attempts = {pilot.start(i) for i in range(N)}
    if set(table) != set(old.PANELS) or any(set(x) != attempts for x in table.values()):
        raise ValueError("Need the exact starting conditions on both timesteps")
    both = old.successful(*[table[p] for p in old.PANELS])
    return np.array([pilot.start(i) in both for i in range(N)], dtype=bool)


def counts(paired):
    if paired.dtype != bool or paired.shape != (N,):
        raise ValueError("Expected 128 paired outcomes")
    view = paired.reshape(old.POSITIONS, len(old.DRIVES), len(old.STARTS))
    return {
        mode: {key: int(view[:, i, j].sum()) for j, key in enumerate(old.STARTS)}
        for i, mode in enumerate(old.DRIVES)
    }


def paired_counts(baseline, current):
    return dict(
        passed=counts(current), gained=counts(current & ~baseline), lost=counts(baseline & ~current)
    )


def outcomes(original, fresh, primary, predictions):
    if (
        REFERENCE not in original
        or primary not in fresh
        or set(original) & set(fresh)
        or set(fresh) != set(predictions)
    ):
        raise ValueError("Duplicate drawing or missing controls")
    baseline = matched(original[REFERENCE])
    known = {name: counts(matched(rows)) for name, rows in original.items()}
    details = {}
    for name, row in fresh.items():
        observed = matched(row)
        tables = {m: old.service(row, m) for m in MOTORS}
        detail = {m: old.compare(old.service(original[REFERENCE], m), t) for m, t in tables.items()}
        by_motor = {m: old.describe(t) for m, t in tables.items()}
        predicted = predictions[name]
        if not predicted or any(a.dtype != bool or a.shape != (N,) for a in predicted.values()):
            raise ValueError("Incomplete motion predictions")
        checks = {key: pilot.confusion(observed, mask) for key, mask in predicted.items()}
        details[name] = dict(
            versus_reference=detail,
            performance=by_motor,
            estimates=checks,
            starts=paired_counts(baseline, observed),
        )
    return dict(
        original=known,
        reference=REFERENCE,
        primary=dict(name=primary, **details[primary]["versus_reference"]["both"]),
        results=details,
    )
