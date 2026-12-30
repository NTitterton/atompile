"""Score a matched change of teeth, a brake increase and three absolute mass budgets."""

from __future__ import annotations

import math

from . import crossed_gears as grid

NEW = tuple(name for name in grid.NAMES if grid.SCHEDULE[name][0] in grid.NEW)


def row(mass, compliance, services):
    if (
        type(mass) is not int
        or mass <= 0
        or type(compliance) is not int
        or not 0 <= compliance <= 8
        or set(services) != set(grid.SERVICES)
    ):
        raise ValueError("Invalid drawing")
    grades = {}
    for kind, stats in services.items():
        n = 128 if kind == "both" else 64
        passes = stats["passing_both"]
        floor = stats["guaranteed_pN_nm"]
        if (
            stats["starts"] != n
            or type(passes) is not int
            or not 0 <= passes <= n
            or stats["all_pass"] is not (passes == n)
            or (floor is not None) != (passes == n)
            or floor is not None
            and (not math.isfinite(floor) or floor <= 0)
        ):
            raise ValueError("Different launch coverage or torque floor")
        grades[kind] = dict(
            qualifies=passes == n and compliance == 8,
            passes=passes,
            starts=n,
            guaranteed_pN_nm=floor,
            mean_with_zeros_pN_nm=stats["mean_with_zeros_pN_nm"],
        )
    if grades["both"]["passes"] != grades["speed"]["passes"] + grades["torque"]["passes"]:
        raise ValueError("Unmatched service starts")
    if grades["both"]["passes"] == 128 and grades["both"]["guaranteed_pN_nm"] != min(
        grades[k]["guaranteed_pN_nm"] for k in ("speed", "torque")
    ):
        raise ValueError("Inconsistent torque guarantee")
    return dict(mass_mDa=mass, static_passes=compliance, services=grades)


def leaders(rows, names):
    """No partial completion can win, even when a mean or the weight looks good."""
    by_drive = {}
    for drive in grid.SERVICES:
        ok = [n for n in names if rows[n]["services"][drive]["qualifies"]]

        def rank(group, drive=drive):
            weight = min((rows[n]["mass_mDa"] for n in group), default=None)
            floors = {n: rows[n]["services"][drive]["guaranteed_pN_nm"] for n in group}
            torque = max(floors.values(), default=None)
            return dict(
                qualified=sorted(group),
                lightest_mDa=weight,
                lightest=sorted(n for n in group if rows[n]["mass_mDa"] == weight),
                peak_floor_pN_nm=torque,
                best=sorted(n for n in group if floors[n] == torque),
            )

        by_drive[drive] = dict(
            all=rank(ok),
            budgets_Da={
                str(cap): rank([n for n in ok if rows[n]["mass_mDa"] <= cap * 1000])
                for cap in grid.CAPS
            },
        )
    return by_drive


def compare(before, after):
    return {
        d: grid.parents.compare(grid.motion.service(before, d), grid.motion.service(after, d))
        for d in grid.SERVICES
    }


def grade(data, loads, parents, compliance, low):
    if (
        set(data) != set(grid.NAMES)
        or set(loads) != set(grid.NAMES)
        or set(parents) != set(grid.NEW)
        or set(compliance) != set(grid.NEW)
        or set(low) != set(grid.PROGRAMS)
    ):
        raise ValueError("Need all six cases, their two parents and both starting-load controls")
    test = grid.summary(data)
    rows = {}
    for name, (body, _) in grid.SCHEDULE.items():
        f = loads[name]
        if (
            f["mass_mDa"] != grid.MASSES[body]
            or f["nominal_pN_nm"] != grid.MIDDLE
            or f["passed"] is not (f["successes"] == 8)
        ):
            raise ValueError("Different static grade")
        rows[name] = row(f["mass_mDa"], f["successes"], test["results"][name])
    for name in grid.NEW:
        f = compliance[name]
        if f["mass_mDa"] + 416608 != grid.MASSES[name] or f["passes"] != 8 or not f["compliant"]:
            raise ValueError("Different 963 parent")
        services = {
            d: grid.motion.describe(grid.motion.service(parents[name], d)) for d in grid.SERVICES
        }
        rows[name] = row(f["mass_mDa"], f["passes"], services)
    swaps = {name: compare(parents[grid.SCHEDULE[name][0]], data[name]) for name in NEW}
    brake = {code: compare(low[code], data[grid.CONTROL + "-" + code]) for code in grid.PROGRAMS}
    return dict(
        primary=test["primary"],
        transfers=test["transfers"],
        drawings=rows,
        budgets={
            k: leaders(rows, n)
            for k, n in (
                ("six", grid.NAMES),
                ("transplants", NEW),
                ("parents", grid.NEW),
                ("paired", NEW + grid.NEW),
            )
        },
        versus_parent=swaps,
        brake_change=brake,
    )
