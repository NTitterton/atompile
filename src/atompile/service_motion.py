"""Paired static and rigid service results for fixed S8 and H16 drawings."""

from __future__ import annotations

from itertools import product

from . import motion_trials as launches

motion = launches.old
SERVICES = motion.g.SERVICES
MIDDLE = 1070
SLOT = 2
CAPS = (90, 92, 94, 96, 98)
CONTROLS = ("reference", "spring-ring")
PRIMARY = ("ring-94", "free-92")
NAMES = tuple(
    sorted([*CONTROLS, *(f"{method}-{cap}" for method in ("ring", "free") for cap in CAPS)])
)


def settings(rule, base):
    """Use the existing Five Loads scoring slot with a different, explicit brake."""
    keys = (
        "span_A",
        "axial_A",
        "register",
        "pitch_ps",
        "pitches",
        "support_nN",
        "supply_cap_eV",
        "conditions",
        "drivers",
        "panels",
    )
    if (
        rule["version"] != "service-motion-1"
        or rule["profile"] != 963
        or tuple(sorted(rule["drawings"])) != NAMES
        or tuple(rule["controls"]) != CONTROLS
        or tuple(rule["mass_percent"]) != CAPS
        or rule["level"] != "middle"
        or rule["load_pN_nm"] != MIDDLE
        or rule["static_directions"] != 8
        or rule["settings"] != {k: base[k] for k in keys}
        or base["loads_pN_nm"][SLOT] != 925
        or rule["positions"] != motion.POSITIONS
        or rule["launches"] != 3072
        or rule["passes"] != 2
        or [rule["primary"][k] for k in ("reference", "candidate", "service")] != [*PRIMARY, "both"]
    ):
        raise ValueError("Changed service motion rules")
    loads = list(base["loads_pN_nm"])
    loads[SLOT] = MIDDLE
    return {**base, "loads_pN_nm": loads}


def static(rule, reference):
    """Join the earlier signed trials on the full carbon-set identity."""
    expected = rule["drawings"]
    if (
        tuple(sorted(expected)) != NAMES
        or reference["torques"]["middle"] != MIDDLE
        or {x["key"] for x in expected.values()} != set(reference["bodies"])
        or len(reference["bodies"]) != len(NAMES)
    ):
        raise ValueError("Different static lineup")
    out = {}
    for name in NAMES:
        spec = expected[name]
        row = reference["bodies"][spec["key"]]
        code = spec["key"] if row["arm"] == "control" else f"{row['arm']}-{row['cap']}"
        level = row["levels"]["middle"]
        hits = level["successes"]
        if (
            name != code
            or type(spec["mass_mDa"]) is not int
            or row["mass_mDa"] != spec["mass_mDa"]
            or level["nominal_pN_nm"] != MIDDLE
            or type(hits) is not int
            or not 0 <= hits <= 8
            or level["passed"] is not (hits == 8)
            or (MIDDLE in row["passing_pN_nm"]) != level["passed"]
        ):
            raise ValueError("Changed static test or drawing")
        out[name] = dict(**spec, passes=hits, compliant=level["passed"])
    for method, name in zip(("ring", "free"), PRIMARY, strict=True):
        passing = [k for k in NAMES if k.startswith(method + "-") and out[k]["compliant"]]
        if not passing or min(passing, key=lambda k: out[k]["mass_mDa"]) != name:
            raise ValueError("Different lightest static drawings")
    return out


def compare(a, b):
    """Use the same starts for both machines and both step limits."""
    pair = motion.compare(a, b)
    common = sorted(
        set.intersection(*(motion.successful(*(data[p] for p in motion.PANELS)) for data in (a, b)))
    )
    if len(common) != pair["matched"]:
        raise ValueError("Unpaired work sample")

    def energy(table):
        out = {}
        for panel in motion.PANELS:
            rows = [table[panel][k] for k in common]
            out[panel] = dict(
                work_eV=motion.mean(x["uniform_eV"] + x["variable_eV"] for x in rows),
                supply_eV=motion.mean(x["supply_eV"] for x in rows),
            )
        return out

    return dict(**pair, reference_energy=energy(a), candidate_energy=energy(b))


def summary(data, checks):
    required = set(product(range(motion.POSITIONS), motion.DRIVES, motion.STARTS))
    if (
        tuple(sorted(data)) != NAMES
        or set(checks) != set(data)
        or any(set(q) != set(motion.PANELS) for q in data.values())
        or any(set(rows) != required for q in data.values() for rows in q.values())
    ):
        raise ValueError("Need every launch on both steps")
    results = {}
    for key in NAMES:
        machine = {drive: motion.describe(motion.service(data[key], drive)) for drive in SERVICES}
        results[key] = dict(
            **checks[key],
            motion=machine,
            qualifies={
                k: checks[key]["compliant"] and row["all_pass"] for k, row in machine.items()
            },
        )
    comparisons = {}
    for left, right in [
        PRIMARY,
        *(("reference", key) for key in PRIMARY),
        *((f"ring-{c}", f"free-{c}") for c in CAPS),
    ]:
        comparisons[left + "/" + right] = {
            d: compare(motion.service(data[left], d), motion.service(data[right], d))
            for d in SERVICES
        }
    standings = {}
    for drive in SERVICES:
        valid = [n for n in NAMES if n not in CONTROLS and results[n]["qualifies"][drive]]
        lightest = min((results[n]["mass_mDa"] for n in valid), default=None)
        torque = {}
        for cap in CAPS:
            inside = {
                n: results[n]["motion"][drive]["guaranteed_pN_nm"]
                for n in valid
                if results[n]["mass_mDa"] * 100 <= cap * results["reference"]["mass_mDa"]
            }
            best = max(inside.values(), default=None)
            torque[str(cap)] = dict(pN_nm=best, names=[n for n, v in inside.items() if v == best])
        standings[drive] = dict(
            qualifying=valid,
            mass_mDa=lightest,
            lightest=[k for k in valid if results[k]["mass_mDa"] == lightest],
            maximum=torque,
        )
    return dict(results=results, comparisons=comparisons, standings=standings)
