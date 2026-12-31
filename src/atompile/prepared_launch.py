"""Pair the original launch grades with the same commands on separately settled rotors."""

from __future__ import annotations

import hashlib
import math
import struct
from itertools import product

from . import angle_tolerance as base
from . import peak_contacts as peaks

PIN = "86757169f3752339bbc387b1bb87adb47d52b63a0ad627467e576570bb1bae30"
NAMES = base.NAMES
METHODS = (*base.ANGLES, "transferred")
JOBS = tuple(product(range(base.POS), base.COLD))


def validate(cfg):
    if (
        cfg["version"] != "prepared-launch-1"
        or tuple(cfg["methods"]) != METHODS
        or (cfg["primary"], cfg["comparison"]) != NAMES
        or tuple(cfg["start"]) != base.COLD
        or cfg["positions"] != base.POS
        or cfg["isolated_span_A"] != 150
        or cfg["shafts_A"] != peaks.AXIS
        or cfg["control_eligible"] != 238
        or cfg["control_poses"] != 256
        or cfg["contact_tolerance"] != peaks.TOL["mismatched_initial_field"]
        or cfg["intervals"] != base.WINDOWS
        or cfg["interval_ps"] != base.TIME
        or cfg["pitch_ps"] != 42
        or cfg["step_fs"] != [5, 1.25]
        or cfg["motor_pN_nm"] != 535
        or cfg["brake_rating_pN_nm"] != 1070
        or cfg["setup_samples"] != base.seat.SAMPLES
        or cfg["cap_eV_per_interval"] != base.seat.CAP
        or cfg["sampled_errors_deg"] != [-0.5, 0, 0.5]
        or cfg["traversals"] != 2
        or cfg["max_attempts"] != len(JOBS) * len(NAMES) * len(METHODS) * len(base.PANELS)
        or cfg["max_steps"] != cfg["max_attempts"] // 2 * base.WINDOWS * (134400 + 537600)
    ):
        raise ValueError("Changed prepared launch protocol")


def angles(equilibria, old):
    """All angles are in pitches in the original coordinate system."""
    where = dict(zip(base.seat.LEVELS, equilibria, strict=True))
    first = base.seat.target(where, "unloaded", base.COLD[0])
    middle = base.seat.target(where, "middle", base.COLD[0])
    centers = dict(unloaded=first, middle=middle, nominal=0.0 if first is not None else None)
    if type(old) is not float or not -0.35 < old < 0.35:
        raise ValueError("Invalid control angle")
    result = {}
    for method, (name, error) in base.ANGLES.items():
        start = centers[name]
        result[method] = None if start is None else start + error / base.DEGREES
    result["transferred"] = old if first is not None else None
    return result


def inspect(scan, prior):
    """Grade the setup charge, even when the subsequent run fails."""
    if set(scan) != {"equilibria", "missing", "paths"}:
        raise ValueError("Unexpected scan fields")
    eq, missing, paths = scan["equilibria"], scan["missing"], scan["paths"]
    where = dict(zip(base.seat.LEVELS, eq, strict=True))
    target = angles(eq, prior)
    absent = {str(k) for k, v in where.items() if v is None}
    if set(missing) != absent or not all(isinstance(v, str) and v for v in missing.values()):
        raise ValueError("Missing seats need a solver reason")
    if set(paths) != {x.hex() for x in target.values() if x is not None}:
        raise ValueError("Different angle paths")
    tasks = {}
    for k, x in target.items():
        arc = None if x is None else paths[x.hex()]
        prep = base.seat.preparation(where[0], x, arc)
        if x is not None and arc[0] != paths[where[0].hex()][0]:
            raise ValueError("Mismatched neutral positions")
        tasks[k] = (x, None if arc is None else arc[-1], prep)
    return tasks


def score(row, choice, source, inertia):
    angle, field, charge = choice
    if angle is None:
        if row is not None or field is not None:
            raise ValueError("Motion without a seat")
        return [base.seat.adjusted(charge, None)]
    if row is None or not math.isfinite(inertia) or inertia <= 0:
        raise ValueError("Missing launch or moment")
    # The integrator can reject the release pose before a single time step.
    if not row["intervals"]:
        x = row["initial"]
        base.boundary(x, source)
        if (
            set(row) != {"initial", "intervals", "trace"}
            or not x[12] < 0.62
            or "setup_clearance" not in charge["rejected"]
            or any(x[i] != 0 for i in (0, 1, 3, 4, 5))
            or row["trace"] != hashlib.sha256(struct.pack("<14d", *x)).hexdigest()
            or not math.isclose(x[13], angle, abs_tol=1e-11, rel_tol=0)
            or any(
                not math.isclose(x[i], field[j], abs_tol=1e-7, rel_tol=0)
                for i, j in ((6, 0), (12, 7))
            )
        ):
            raise ValueError("Invalid collision at release")
        return [
            dict(
                ok=False,
                status="collision",
                rejected=["collision", *charge["rejected"]],
                mean_torque_pN_nm=None,
            )
        ]
    return base.check(source, angle, field, charge, row, inertia)


def valid_keys(steps):
    if set(steps) != set(base.PANELS) or any(set(group) != set(JOBS) for group in steps.values()):
        raise ValueError("Missing starts or step sizes")
    ids = set()
    for k in JOBS:
        valid = True
        for group in steps.values():
            seq = group[k]
            if not 1 <= len(seq) <= base.WINDOWS:
                raise ValueError("Expected one to three intervals")
            if not base.passed(seq, base.WINDOWS):
                valid = False
        if valid:
            ids.add(k)
    return ids


def original(rows):
    """Recover the passing starts from the IDs first lost in each original interval."""
    if len(rows) != base.WINDOWS:
        raise ValueError("Missing original interval")
    kept = set(JOBS)
    for report in rows:
        lost = list(map(tuple, report["newly_failed"]))
        if len(lost) != len(set(lost)) or not set(lost) <= kept:
            raise ValueError("Unexpected original failure count")
        kept.difference_update(lost)
        if len(kept) != report["passes"]:
            raise ValueError("Unmatched previous grade")
    return kept


def pair(old, new):
    if not (old | new) <= set(JOBS):
        raise ValueError("Changed position or command")
    return dict(
        before=len(old),
        after=len(new),
        retained=len(old & new),
        gained=sorted(new - old),
        lost=sorted(old - new),
        neither=sorted(set(JOBS) - old - new),
        both_directions=[j for j in range(base.POS) if all((j, d) in new for d in base.COLD)],
    )


def summarize(methods, reference):
    if set(methods) != set(METHODS):
        raise ValueError("Missing prepared settings")
    old = {k: original(rows) for k, rows in reference["through_window"].items()}
    if set(old) != set(base.ANGLES):
        raise ValueError("Missing drawing angle")
    new = {k: valid_keys(rows) for k, rows in methods.items()}
    panel = {k: methods[k] for k in base.ANGLES}
    current = base.summarize(panel)
    # Use the same interval grader for the exact transferred angle. No offsets
    # were measured around it, so do not quote a tolerance on the transfer.
    transfer = base.summarize(dict(panel, middle=methods["transferred"]))
    transfer_rows = transfer["through_window"]["middle"]
    if original(transfer_rows) != new["transferred"]:
        raise ValueError("Changed transferred grades")
    paired = {k: pair(old["middle" if k == "transferred" else k], v) for k, v in new.items()}
    tolerance = {}
    for center in ("middle", "nominal"):
        labels = [k for k, (which, _) in base.ANGLES.items() if which == center]
        x = set.intersection(*(old[k] for k in labels))
        y = set.intersection(*(new[k] for k in labels))
        if (
            len(x) != reference["sampled_tolerance"][center]["passes"]
            or len(y) != current["sampled_tolerance"][center]["passes"]
        ):
            raise ValueError("Changed offset intersection")
        tolerance[center] = pair(x, y)
    return dict(
        paired=paired,
        tolerance=tolerance,
        prepared=current,
        transferred=transfer_rows,
        recalibration=pair(new["transferred"], new["middle"]),
    )
