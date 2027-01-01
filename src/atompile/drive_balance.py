"""Verify both associations of contact energy before checking a long rigid drive.

The recorder adds kinetic change to final contact energy before subtracting
initial contact energy. The independent window audit adds the contact
difference to the kinetic change. They can differ in the last floating-point
place. At almost zero work the relative difference can be much larger.
"""

from __future__ import annotations

import math

from . import common_drive as drive


def fractions(change, m):
    """Reproduce the torque recorder, including the small-work denominator."""
    work = m["net_work_ev"]
    delivered = m["load_work_ev"]
    positive = m["positive_work_ev"]
    residual = work - delivered - change
    error = abs(residual) / max(1e-8, positive, delivered, abs(change))
    cost = positive + max(0.0, -change)
    efficiency = delivered / cost if cost > 1e-10 and m["status"] == "completed" else None
    return residual, error, efficiency


def passes(error, efficiency):
    return error <= 0.005 and efficiency is not None and 0 <= efficiency <= 1 + 2 * error + 1e-8


def window(start, part):
    """Verify the saved quantities exactly. Give the audit ratios in its own convention."""
    m = part["result"]
    stop = part["end"]
    a, b = start[6], stop[6]
    kinetic = m["delta_driver_ev"] + m["delta_follower_ev"]
    observed = (kinetic + b) - a
    reference = kinetic + (b - a)
    expected = fractions(observed, m)
    if (
        observed != m["delta_energy_ev"]
        or b - a != m["delta_contact_ev"]
        or expected != (m["energy_error_ev"], m["energy_error_fraction"], m["delivery_fraction"])
        or not all(map(math.isfinite, (observed, reference, *expected[:2])))
    ):
        raise ValueError("Different saved energy balance")
    # Each expression rounds twice. Bound the two rounding errors on each side.
    limit = sum(math.ulp(v) for v in (kinetic + b, observed, b - a, reference))
    if abs(reference - observed) > limit:
        raise ValueError("Unexplained residual")
    _, relative, fraction = fractions(reference, m)
    if passes(*expected[1:]) != passes(relative, fraction):
        raise ValueError("Energy decision depends on summation order")
    if (relative, fraction) == expected[1:]:
        return part
    # No change to the physical quantities, statuses, credits or archived rows.
    return dict(part, result=dict(m, energy_error_fraction=relative, delivery_fraction=fraction))


def view(row):
    if row is None or "startup" not in row:
        return row
    start = row["boundary"]
    later = []
    for part in row["later"]:
        later.append(window(start, part))
        start = part["end"]
    return dict(row, later=later)


def check(row, source, seat, moment, method, windows):
    return drive.check(view(row), source, seat, moment, method, windows)
