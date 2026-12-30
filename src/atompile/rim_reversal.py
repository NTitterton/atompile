"""Can a reverse push recover a previous unloaded gear geometry?"""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import rim_recovery as r

DISTANCE = r.THRESHOLDS[1]
ENERGY = r.ENERGY


def schedule(step):
    """Each branch independently starts at B. A zero is a separate relaxation."""
    if not isinstance(step, str) or step not in {
        f"{i}.{k}" for i in range(8) for k in r.flex.LEVELS
    }:
        raise ValueError("Expected a previously measured positive pulse")
    j, force = map(int, step.split("."))
    series = {
        "cycle": (j, (-force, 0, force, 0) * 2),
        "hold": (j, (0,)),
        "write": (j, (force, 0)),
        "other": ((j + 4) % 8, (-force, 0)),
    }
    if force == 500:
        series["strong"] = (j, (-1000, 0))
    return series


def select(summary):
    """Keep paths separate, including duplicate crossings of one body."""
    outcomes = summary["outcomes"]
    if set(outcomes) != set(r.PATHS):
        raise ValueError("Missing return path")
    selected = {}
    for mode, series in outcomes.items():
        for uid, steps in series["results"].items():
            if steps is None:
                continue
            for step, row in steps.items():
                if row["status"] != "resolved" or row["passes"][1]:
                    continue
                schedule(step)
                if not row["max_A"] > 2 * DISTANCE or not row["change_eV"] < -ENERGY:
                    raise ValueError("References must be distinct")
                selected[(mode + "." + uid, step)] = row
    return selected


def measure(z, a, b, y, ea, eb, ey):
    """Project a displacement onto the direction from A to B without aligning sites."""
    if not all(r.flex.real(q) for q in (ea, eb, ey)):
        raise ValueError("Missing energy")
    da = r.displacements(z, a, y)
    db = r.displacements(z, b, y)
    separation = b - a
    if np.linalg.norm(separation, axis=1).max() <= 2 * DISTANCE:
        raise ValueError("Overlapping reference neighborhoods")
    scale = np.sum(separation**2)
    along = float(np.sum(separation * (y - a)) / scale)
    orthogonal = float(np.sqrt(np.sum((y - a - along * separation) ** 2) / scale))
    return dict(A=da, B=db, from_A_eV=ey - ea, from_B_eV=ey - eb, along=along, off_axis=orthogonal)


def label(measurement):
    matches = []
    for name in ("A", "B"):
        error = measurement[f"from_{name}_eV"]
        lengths = [measurement[name][key]["maximum_A"] for key in ("C", "H")]
        if not r.flex.real(error) or not all(r.flex.real(x) and x >= 0 for x in lengths):
            raise ValueError("Missing comparison")
        if abs(error) <= ENERGY and max(lengths) <= DISTANCE:
            matches.append(name)
    if len(matches) > 1:
        raise ValueError("Ambiguous references")
    return matches[0] if matches else "other"


def status(row, limits):
    if row["failure"] is not None:
        if any(row[k] is not None for k in ("record", "audit", "relative")) or not (
            isinstance(row["failure"], str) and row["failure"]
        ):
            raise ValueError("Invalid stop")
        return "stopped"
    item = row["record"]
    if any(
        not r.flex.real(row["audit"][key]) or not 0 <= row["audit"][key] <= 2e-6
        for key in ("delta_eV", "delta_eV_A")
    ):
        raise ValueError("Inconsistent force audit")
    bad, damaged = r.flex.faults(item, limits)
    if bad:
        return "unresolved"
    if damaged:
        return "damaged"
    if item["nominal_pN_nm"]:
        return "loaded"
    return label(row["relative"])


def grade(step, arms, limits):
    plan = schedule(step)
    if set(arms) != set(plan):
        raise ValueError("Changed reversal test")
    results = {}
    for name, (j, loads) in plan.items():
        data = arms[name]
        outcomes = []
        stop = None
        if not isinstance(data, list) or not 0 < len(data) <= len(loads):
            raise ValueError("Wrong branch length")
        for i, row in enumerate(data):
            if stop or any(
                type(row[key]) is not int or row[key] != v
                for key, v in [("sector", j), ("load", loads[i])]
            ):
                raise ValueError("Wrong reversal order")
            if row["failure"] is None and (
                type(row["record"]["nominal_pN_nm"]) is not int
                or row["record"]["nominal_pN_nm"] != loads[i]
            ):
                raise ValueError("Wrong moment")
            decision = status(row, limits)
            if decision in ("unresolved", "damaged", "stopped"):
                stop = dict(index=i, reason=decision)
            elif decision != "loaded":
                outcomes.append(decision)
        if not stop and len(data) != len(loads):
            raise ValueError("Incomplete branch")
        results[name] = dict(returns=outcomes, stop=stop)
    repeated = results["cycle"]["returns"]
    controls = all(results[key]["returns"] == ["B"] for key in ("write", "hold"))
    return dict(
        arms=results,
        first=repeated[0] if repeated else "unavailable",
        controls=controls,
        alternating=repeated == list("ABAB"),
        success=controls and repeated == list("ABAB"),
    )


def totals(results):
    counts = {}
    for mode in r.PATHS:
        checks = [v for key, v in results.items() if key.startswith(mode + ".")]
        counts[mode] = dict(
            trials=len(checks),
            first=dict(Counter(t["first"] for t in checks)),
            controls=sum(t["controls"] for t in checks),
            alternating=sum(t["alternating"] for t in checks),
            success=sum(t["success"] for t in checks),
            by_arm={
                name: dict(
                    Counter(
                        (b["returns"] or ["unavailable"])[0]
                        for t in checks
                        if (b := t["arms"].get(name))
                    )
                )
                for name in schedule("0.500")
            },
            stops=dict(
                Counter(
                    z["stop"]["reason"] for t in checks for z in t["arms"].values() if z["stop"]
                )
            ),
        )
    if sum(v["trials"] for v in counts.values()) != len(results):
        raise ValueError("Unknown origin")
    return counts
