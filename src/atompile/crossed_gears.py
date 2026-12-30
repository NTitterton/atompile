"""Preregistered cross of three carbon interiors and two equal-mass tooth programs."""

from __future__ import annotations

from itertools import product

from . import service_motion as parents

BODIES = ("free-92", "ring-94", "search-296")
NEW = BODIES[:2]
CONTROL = BODIES[-1]
PROGRAMS = {"uniform": "0000000000000000", "indexed": "2121011122020131"}
SCHEDULE = {f"{b}-{p}": (b, p) for b, p in product(BODIES, PROGRAMS)}
NAMES = tuple(sorted(SCHEDULE))
CAPS = (116000, 126000, 129000)
MASSES = dict(zip(BODIES, (125494117, 128190204, 115570736), strict=True))
SLOT, MIDDLE = parents.SLOT, parents.MIDDLE
motion, launches, SERVICES = parents.motion, parents.launches, parents.SERVICES


def settings(rule, base, reference):
    result = parents.settings(reference, base)
    if (
        rule["version"] != "crossed-gears-1"
        or rule["teeth"] != PROGRAMS
        or rule["body"]
        != {**{n: reference["drawings"][n]["key"] for n in NEW}, CONTROL: "240317-refresh-296"}
        or rule["masks"] != [451, 707, 835, 899]
        or rule["moving_mass_mDa"] != MASSES
        or rule["change_limit_A"] != 0.05
        or rule["load_pN_nm"] != MIDDLE
        or rule["settings"] != reference["settings"]
        or rule["mass_caps_Da"] != list(CAPS)
        or rule["positions"] != motion.POSITIONS
        or (rule["drawings"], rule["independent_loads"], rule["launches"]) != (6, 48, 1536)
        or rule["steps_fs"] != [5, 1.25]
        or (rule["repeats"], rule["traversals"]) != (1, 2)
    ):
        raise ValueError("Changed crossed-gear assignment")
    return result


def check_geometry(drawings, reference):
    if tuple(sorted(drawings)) != NAMES:
        raise ValueError("Need all six drawings")
    for name, (body, code) in SCHEDULE.items():
        q = drawings[name]
        if (
            q["name"] != name
            or q["word"] != PROGRAMS[code]
            or q["mass_mDa"] != MASSES[body]
            or any(
                q[k] != reference[k]
                for k in ("driver", "driver_atoms", "envelope_A", "diameters_A")
            )
            or not all(
                0 <= q[k] <= 0.05 for k in ("body_change_A", "tooth_change_A", "total_change_A")
            )
            or q["period"] != (1 if code == "uniform" else 16)
            or q["program"] != [(451, 707, 835, 899)[int(x)] for x in PROGRAMS[code]]
        ):
            raise ValueError(f"Changed geometry or balance on {name}")
    if len({x["follower"] for x in drawings.values()}) != len(NAMES):
        raise ValueError("Duplicate gear")
    for b in BODIES:
        pair = [drawings[f"{b}-{k}"] for k in PROGRAMS]
        if any(pair[0][k] != pair[1][k] for k in ("interior", "follower_atoms")):
            raise ValueError("Changed the interior with the teeth")


def compare(data, left, right):
    return {
        d: parents.compare(motion.service(data[left], d), motion.service(data[right], d))
        for d in SERVICES
    }


def summary(data):
    required = set(product(range(motion.POSITIONS), motion.DRIVES, motion.STARTS))
    if tuple(sorted(data)) != NAMES or any(
        set(table) != set(motion.PANELS) or any(set(r) != required for r in table.values())
        for table in data.values()
    ):
        raise ValueError("Need the same 128 starts on both steps for every drawing")
    results = {
        name: {d: motion.describe(motion.service(data[name], d)) for d in SERVICES}
        for name in NAMES
    }
    changes = {body: compare(data, body + "-uniform", body + "-indexed") for body in BODIES}
    interiors = {
        f"{a}/{b}-{p}": compare(data, a + "-" + p, b + "-" + p)
        for p in PROGRAMS
        for a, b in ((CONTROL, NEW[0]), (CONTROL, NEW[1]), (NEW[1], NEW[0]))
    }
    primary = {b: len(changes[b]["both"]["gained"]) - len(changes[b]["both"]["lost"]) for b in NEW}
    return dict(
        results=results,
        changes=changes,
        interiors=interiors,
        primary=primary,
        transfers=all(v > 0 for v in primary.values()),
    )
