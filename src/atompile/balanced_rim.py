"""Choose composition-matched finalists and grade the balanced-rim load cycles."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from . import compliance as c
from . import five_chains as five

STATES = ("passed", "failed", "unresolved")


def select(rows):
    """Names use pair mass only after checking that it identifies the composition."""
    by_mass = defaultdict(dict)
    controls = {}
    excluded = Counter()
    seen = {}
    for entry in rows:
        mask = entry.get("mask")
        if mask:
            if mask in controls or mask not in set(five.masks()):
                raise ValueError("Invalid or repeated control")
            controls[mask] = None
        info = entry.get("drawing")
        if info is None:
            excluded[entry["excluded"]] += 1
            continue
        uid = entry["carbon_sha256"]
        if uid in seen and seen[uid] != info:
            raise ValueError("Same sites with different results")
        seen[uid] = info
        if mask:
            controls[mask] = uid
        else:
            by_mass[info["mass_mDa"]][uid] = info
    if set(controls) != set(five.masks()) or not by_mass:
        raise ValueError("Incomplete control or edit inventory")
    pairs = {}
    choices = {u for u in controls.values() if u is not None}
    for mass, options in sorted(by_mass.items()):
        counts = {tuple(row["composition"]) for row in options.values()}
        if len(counts) != 1:
            raise ValueError("Different compositions at the same mass")
        spring = [
            (c.number(v["spring_A2"]), u) for u, v in options.items() if v["spring_A2"] is not None
        ]
        closest = min((c.nonnegative(v["shaft_A"]), u) for u, v in options.items())[1]
        strongest = min((-k, u) for k, u in spring)[1] if spring else None
        if strongest:
            choices.add(strongest)
        choices.add(closest)
        pairs[str(mass)] = dict(
            composition=list(next(iter(counts))),
            candidates=len(options),
            solved=len(spring),
            spring=strongest,
            shaft=closest,
        )
    return dict(
        attempts=len(rows),
        excluded=dict(sorted(excluded.items())),
        eligible=len(seen),
        controls=controls,
        pairs=pairs,
        finalists={u: seen[u] for u in sorted(choices)},
    )


def summary(rows):
    """Keep ties. A lighter failed or unresolved drawing cannot win."""
    totals = Counter(r["status"] for r in rows.values())
    passed = {u: k["mass_mDa"] for u, k in rows.items() if k["status"] == "passed"}
    floor = min(passed.values(), default=None)
    return dict(
        total=len(rows),
        **{v: totals[v] for v in STATES},
        minimum_mDa=floor,
        lightest=sorted(u for u, m in passed.items() if m == floor),
    )


def compare(pairs, rows):
    seen = set()
    outcomes = Counter()
    changes = {}
    for mass, pair in pairs.items():
        a, b = pair["spring"], pair["shaft"]
        if not b or any(
            u is not None
            and (
                u not in rows
                or str(rows[u]["mass_mDa"]) != mass
                or rows[u]["composition"] != pair["composition"]
            )
            for u in (a, b)
        ):
            raise ValueError("Mismatched pair")
        seen.update({a, b} - {None})
        if a is None:
            outcomes["missing_spring"] += 1
        elif a == b:
            outcomes["same"] += 1
        elif "unresolved" in (rows[a]["status"], rows[b]["status"]):
            outcomes["unresolved"] += 1
        else:
            x, y = (rows[u]["status"] == "passed" for u in (a, b))
            outcomes[
                "both" if x and y else "spring_only" if x else "shaft_only" if y else "neither"
            ] += 1
            changes[mass] = rows[a]["peak_mdeg"] - rows[b]["peak_mdeg"]
    values = list(changes.values())
    return dict(
        groups=len(pairs),
        drawings=len(seen),
        outcomes={
            k: outcomes[k]
            for k in (
                "same",
                "missing_spring",
                "unresolved",
                "both",
                "spring_only",
                "shaft_only",
                "neither",
            )
        },
        comparable=len(values),
        smaller=sum(v < 0 for v in values),
        larger=sum(v > 0 for v in values),
        equal=values.count(0),
        median_mdeg=median(values) if values else None,
        peak_spring_minus_shaft_mdeg=changes,
    )


def scores(cfg, plan, grades):
    if set(grades) != set(plan["finalists"]):
        raise ValueError("Grades do not match nominated drawings")
    rows = {}
    for uid, draw in plan["finalists"].items():
        grade = grades[uid]
        state = grade["status"]
        if state not in STATES or state != "unresolved" and len(grade["loaded_mdeg"]) != 4:
            raise ValueError("Invalid or incomplete decision")
        mass = draw["mass_mDa"]
        if (
            type(mass) is not int
            or mass <= 0
            or max(c.nonnegative(draw[k]) for k in ("combined_A", "interior_A"))
            > cfg["maximum_shift_A"]
        ):
            raise ValueError("Ineligible drawing")
        angles = list(map(c.number, grade["loaded_mdeg"]))
        budget = 1000 * mass <= cfg["budget_per_thousand"] * cfg["reference_pair_mDa"]
        rows[uid] = dict(
            mass_mDa=mass,
            composition=draw["composition"],
            shaft_A=draw["shaft_A"],
            within_budget=budget,
            near_shaft=draw["near_shaft"],
            status=state,
            loaded_mdeg=angles,
            peak_mdeg=max(map(abs, angles)) if state != "unresolved" else None,
        )
    controls = {mask: rows[uid] for mask, uid in plan["controls"].items() if uid is not None}
    nominated = {
        u: rows[u]
        for pair in plan["pairs"].values()
        for u in (pair["spring"], pair["shaft"])
        if u is not None
    }
    if set(rows) != set(nominated).union(plan["controls"].values()) - {None}:
        raise ValueError("Unassigned drawing")
    leaders = {}
    for name, v in [("all", rows), ("controls", controls), ("nominated", nominated)]:
        leaders[name] = {
            k: summary(
                {
                    u: m
                    for u, m in v.items()
                    if (not weight or m["within_budget"]) and (not shaft or m["near_shaft"])
                }
            )
            for k, weight, shaft in (
                ("any", False, False),
                ("budget", True, False),
                ("shaft", False, True),
                ("both", True, True),
            )
        }
    return dict(leaders=leaders, comparison=compare(plan["pairs"], rows), drawings=rows)
