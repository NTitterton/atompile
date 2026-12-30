"""Query measured gear outcomes using the standard library alone.

A row is one physical drawing, one shaft placement and one nominal brake.
Keep the two motors together until the caller explicitly chooses a duty.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

LOADS = (650, 787.5, 925, 1062.5, 1200)
MOTORS = ("speed", "torque", "both")
OBJECTIVES = ("torque", "power", "mass", "diameter")
STUDIES = ("five-loads", "small-rim", "compact-drive")
SHIMS = 136_335.168
S8 = "8dda0809d3ba7930da08205a4c0b26ef0898ab212f22cf4f033f421a90fe8954"
DRIVER_DIAMETER = 67.89224798564238
STATES = ("passed", "failed", "unresolved", "unmeasured")
PINS = {
    "five-loads-plan": "e0e188b217c456f534359af284c4f7939e6f73307d3a6f669fb3ba3eb56ade42",
    "five-loads": "204ba5cc305f884ff573e53f3779cace91581c2ef21e74c4e1cd124db2ff5f68",
    "compliance": "2eb72ec81d4d9db54ed1f4368c2e11d45c62b25ac667d3b1bc9baab4a24d2786",
    "small-rim-plan": "dff55d11eb916eb7e419fe14ceeec2d44ea99e083eaf40dfd6994d3cd05f1eb3",
    "compact-drive-plan": "336420905e661ba8be9956e2945b0696353d383c3c0d8f79ef8c6f4ba4c065bc",
    "small-rim": "110275699c92fec55ae3802ade2b7fab9261734d593e95dae2e4fa1501a8b360",
    "compact-drive": "83dae0ba3f78a60005a39cb42be52ba3d6e662772d280de29750e45d6fff62ab",
    "compact-drive-motion": "b7adb2da51b8055d8755e92dc011a92587b6c71f44ec0ca110e59bc8fe305590",
}


def number(value, label, *, positive=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or positive
        and value == 0
    ):
        raise ValueError(f"Invalid {label}")
    return value


def duty(source, n):
    """A failed start makes a floor unavailable, even if other starts did work."""
    passed = source["passing_both"]
    if (
        type(passed) is not int
        or not 0 <= passed <= n
        or source["starts"] != n
        or source.get("qualified", passed == n) is not (passed == n)
    ):
        raise ValueError("Inconsistent starts")
    changes = {}
    for step, which in (("first", "coarse_only"), ("second", "fine_only")):
        mechanically = source[step + "_passed"]
        blocked = source[step + "_over_cap"]
        extra = source[step + "_only"]
        if (
            any(type(v) is not int or not 0 <= v <= n for v in (mechanically, blocked, extra))
            or mechanically - blocked != passed + extra
        ):
            raise ValueError("Inconsistent step counts")
        changes[which] = extra
    if passed + sum(changes.values()) > n:
        raise ValueError("Too many distinct starts")
    floor = source["guaranteed_pN_nm"]
    power = source["min_shared_power_nW"]
    energy = source["max_shared_input_eV"]
    if (floor is None) != (passed < n) or any(
        (v is None) != (passed == 0) for v in (power, energy)
    ):
        raise ValueError("Missing or undeserved score")
    if passed:
        number(power, "power")
        if number(energy, "energy") > 80:
            raise ValueError("Input over the common cap")
    if floor is not None:
        number(floor, "torque", positive=True)
    return dict(
        count=passed,
        starts=n,
        **changes,
        torque_pN_nm=floor,
        power_nW=power if passed == n else None,
        input_eV=energy if passed == n else None,
    )


def motors(summary):
    if set(summary) != set(MOTORS):
        raise ValueError("Need both motors and their joint score")
    d = {k: duty(summary[k], 64 if k == "both" else 32) for k in MOTORS}
    a, b, c = (d[k] for k in MOTORS)
    for key in ("count", "coarse_only", "fine_only"):
        if c[key] != a[key] + b[key]:
            raise ValueError("Inconsistent joint counts")
    if c["count"] == 64:
        for key, compare in (("torque_pN_nm", min), ("power_nW", min), ("input_eV", max)):
            if c[key] != compare(a[key], b[key]):
                raise ValueError("Inconsistent joint scores")
    return d


def condition(study, name, geometry, state, mount, placement, load, summary):
    """All reports use the same S8 driver, register 5 and −5.75 Å offset."""
    span = number(placement["span_A"], "spacing", positive=True)
    x, y, z = (number(v, "swept box", positive=True) for v in placement["envelope_A"])
    m = geometry["mass_mDa"]
    sha = geometry["follower"]
    if (
        study not in STUDIES
        or load not in LOADS
        or geometry["driver"] != S8
        or type(m) is not int
        or m <= 0
        or len(sha) != 64
        or not all(c in "0123456789abcdef" for c in sha)
        or state not in STATES
        or (state == "unmeasured") != (study == "five-loads" and name == "intact")
        or geometry["diameters_A"] != [DRIVER_DIAMETER, y]
        or abs(span + (DRIVER_DIAMETER + y) / 2 - x) > 1e-10
        or mount not in ("fixed", "closer")
        or span != (81.5 if mount == "fixed" else 79.32001084458014)
    ):
        raise ValueError("Unmatched geometry or mounting")
    return dict(
        name=name,
        sources={study: name},
        follower=sha,
        mass_mDa=m,
        atoms=4518 + geometry["follower_atoms"],
        compliance=state,
        mount=mount,
        span_A=span,
        envelope_A=[x, y, z],
        load_pN_nm=load,
        service=motors(summary),
    )


def five(plan, report, static):
    lineup = plan["drawings"]
    if len(lineup) != 12 or set(lineup) - {"intact"} != set(static["judgments"]):
        raise ValueError("Wrong Five Loads inventory")
    table = {}
    for motor in MOTORS:
        for row in report["services"][motor]["comparisons"]:
            name, load = row["body"], row["load_pN_nm"]
            key = (name, load, motor)
            if key in table or row["mass_mDa"] != lineup[name]["mass_mDa"]:
                raise ValueError("Ambiguous trial")
            table[key] = row
    for name, shape in lineup.items():
        state = "unmeasured" if name == "intact" else static["judgments"][name]["status"]
        setup = dict(span_A=81.5, envelope_A=shape["envelope_A"])
        for load in LOADS:
            group = {motor: table.pop((name, load, motor)) for motor in MOTORS}
            yield condition(STUDIES[0], name, shape, state, "fixed", setup, load, group)
    if table:
        raise ValueError("Unexpected load")


def smaller(study, plan, report, launches=None):
    compact = study == STUDIES[2]
    lineup = plan["drawings"]
    trials = launches["summary"] if compact else report["motion"]
    static = report["drawings"] if compact else report["elastic"]
    if set(lineup) != set(static) or set(lineup) != set(trials):
        raise ValueError("Missing gear")
    if len(lineup) != (3 if compact else 40) or (compact and plan["load_pN_nm"] != 925):
        raise ValueError("Wrong inventory")
    for name, shape in lineup.items():
        state = static[name]["compliance" if compact else "status"]
        if compact:
            diameter = shape["mounts"]["fixed"]["envelope_A"][1]
            shape = dict(
                shape,
                driver=plan["driver"],
                follower_atoms=shape["atoms"],
                diameters_A=[DRIVER_DIAMETER, diameter],
            )
            if shape["mass_mDa"] != static[name]["mass_mDa"]:
                raise ValueError("Wrong compact mass")
        if set(trials[name]) != set(shape["mounts"]):
            raise ValueError("Wrong mountings")
        for mount, setup in shape["mounts"].items():
            yield condition(study, name, shape, state, mount, setup, 925, trials[name][mount])


def combine(rows):
    """Merge the two control measurements only if every shared value agrees."""
    cases, forms = {}, {}
    for row in rows:
        sha = row["follower"]
        shape = [row[k] for k in ("mass_mDa", "atoms", "compliance")] + row["envelope_A"][1:]
        if forms.setdefault(sha, shape) != shape:
            raise ValueError("Conflicting pair properties")
        key = (sha, row["span_A"], row["load_pN_nm"])
        if key not in cases:
            cases[key] = dict(row, sources=row["sources"].copy())
            continue
        ref = cases[key]
        if set(ref["sources"]) & set(row["sources"]) or any(
            ref[k] != v for k, v in row.items() if k not in ("name", "sources")
        ):
            raise ValueError("Conflicting or repeated control")
        ref["sources"].update(row["sources"])
    return list(cases.values())


def inventory(rows):
    return dict(
        shapes=len({r["follower"] for r in rows}),
        mountings=len({(r["follower"], r["span_A"]) for r in rows}),
        settings=len(rows),
        launches=len(rows) * 128,
    )


LINEUPS = ("five", "all")


def catalog(root=Path("reports"), *, lineup=LINEUPS[-1]):
    """Read pinned public summaries. Never silently skip an unfinished study."""
    digests = {}

    def read(name):
        raw = (Path(root) / (name + ".json")).read_bytes()
        stamp = hashlib.sha256(raw).hexdigest()
        if stamp != PINS.get(name):
            raise ValueError(f"Unverified source {name}")
        digests[name] = stamp
        return json.loads(raw)

    if lineup not in LINEUPS:
        raise ValueError("Unknown lineup")
    rows = []
    for study in STUDIES[: 1 if lineup == "five" else 3]:
        plan = read(study + "-plan")
        data = read(study)
        if data["plan"] != digests[study + "-plan"]:
            raise ValueError("Wrong drawing list")
        if study == STUDIES[0]:
            rows.extend(five(plan, data, read("compliance")))
        elif study == STUDIES[1]:
            rows.extend(smaller(study, plan, data))
        else:
            motion = read("compact-drive-motion")
            if data["motion"] != digests["compact-drive-motion"] or motion["plan"] != data["plan"]:
                raise ValueError("Different launch grid")
            rows.extend(smaller(study, plan, data, motion))
    items = combine(rows)
    counts = inventory(items)
    if tuple(counts.values()) != ((12, 12, 60, 7680) if lineup == "five" else (53, 92, 140, 17920)):
        raise ValueError("Incomplete coverage")
    return dict(sources=digests, inventory=counts, rows=items)


def screen(
    data,
    *,
    service="speed",
    goal="torque",
    compliant=False,
    mass_Da=None,
    diameter_nm=None,
    width_nm=None,
    brake_pN_nm=None,
    min_torque_pN_nm=None,
    mount=None,
):
    """Rank one qualifying condition per shape. Use exact comparisons before display.

    For the isolated flex test, no brake applies. Filter the pair by the chosen
    dimensions, then represent the geometry by its narrowest permitted mounting.
    """
    static = service == "flex"
    if service not in (*MOTORS, "flex") or goal not in OBJECTIVES:
        raise ValueError("Choose a known service and goal")
    if type(compliant) is not bool or mount not in (None, "fixed", "closer"):
        raise ValueError("Check compliance and mounting constraints")
    if static and (
        goal not in ("mass", "diameter") or brake_pN_nm is not None or min_torque_pN_nm is not None
    ):
        raise ValueError("Flex alone cannot measure torque or power")
    if brake_pN_nm is not None and brake_pN_nm not in LOADS:
        raise ValueError("Choose a measured brake")
    for value in (mass_Da, diameter_nm, width_nm, min_torque_pN_nm):
        if value is not None:
            number(value, "limit")
    within = [
        r
        for r in data["rows"]
        if (brake_pN_nm is None or r["load_pN_nm"] == brake_pN_nm)
        and (mount is None or r["mount"] == mount)
        and (mass_Da is None or r["mass_mDa"] / 1000 <= mass_Da)
        and (width_nm is None or r["envelope_A"][0] / 10 <= width_nm)
        and (diameter_nm is None or r["envelope_A"][1] / 10 <= diameter_nm)
    ]
    shapes = {row["follower"]: row["compliance"] for row in within}
    states = Counter(shapes.values())
    tests = [r for r in within if not (static or compliant) or r["compliance"] == "passed"]
    candidates = []
    best = None
    for r in tests:
        x, y, z = r["envelope_A"]
        if static:
            trial = None
        else:
            trial = r["service"][service]
            count = trial["count"]
            best = max(best or 0, count)
            if trial["torque_pN_nm"] is None or (
                min_torque_pN_nm is not None and trial["torque_pN_nm"] < min_torque_pN_nm
            ):
                continue
        candidates.append(
            dict(
                name=r["name"],
                sources=r["sources"],
                follower=r["follower"],
                mass_Da=r["mass_mDa"] / 1000,
                atoms=r["atoms"],
                diameter_nm=y / 10,
                width_nm=x / 10,
                depth_nm=z / 10,
                compliance=r["compliance"],
                mount=r["mount"],
                span_nm=r["span_A"] / 10,
                brake_pN_nm=None if static else r["load_pN_nm"],
                torque_pN_nm=None if static else trial["torque_pN_nm"],
                power_nW=None if static else trial["power_nW"],
                input_eV=None if static else trial["input_eV"],
            )
        )

    def order(x):
        values = dict(
            mass=x["mass_Da"],
            diameter=x["diameter_nm"],
            power=-(x["power_nW"] or 0),
            torque=-(x["torque_pN_nm"] or 0),
        )
        return (
            values[goal],
            values["mass"],
            values["diameter"],
            values["torque"],
            x["width_nm"],
            x["name"],
            x["brake_pN_nm"] or 0,
        )

    by_shape = {}
    for item in sorted(candidates, key=order):
        by_shape.setdefault(item["follower"], item)
    hits = list(by_shape.values())
    return dict(
        service=service,
        goal=goal,
        filtered_shapes=len(shapes),
        compliance_counts={k: states[k] for k in STATES},
        eligible_shapes=len({row["follower"] for row in tests}),
        examined_settings=None if static else len(tests),
        best_passing_starts=best,
        starts=None if static else (64 if service == "both" else 32),
        qualified_settings=None if static else len(candidates),
        qualified_shapes=len(hits),
        tied_at_best=sum(order(x)[0] == order(hits[0])[0] for x in hits),
        ranked=hits,
    )
