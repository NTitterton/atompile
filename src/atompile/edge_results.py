"""Keep trimmed paths separate from the mass-matched follow-up controls."""

from __future__ import annotations

from . import edge_trimming as e

old = e.previous


def validate(plan, prior):
    old.verify(prior)
    if (
        plan["rules"] != e.RULES
        or set(plan["paths"]) != set(e.PLANS)
        or set(plan["matched"]) != {str(100 - n) for n in old.TARGETS}
        or set(plan["nominees"]) != set(plan["roster"])
        or set(plan["nominees"]) != set(plan["rotated_A2"])
    ):
        raise ValueError("Incomplete nominations")
    used = set()
    start = set(e.first(prior)["removed"])
    for mode in e.PLANS:
        slots = plan["paths"][mode]["slots"]
        if set(slots) != set(map(str, e.PERCENT)):
            raise ValueError("Incomplete trimming caps")
        earlier = start
        last, step = e.START, 0
        for level in e.PERCENT:
            slot = slots[str(level)]
            if slot is None:
                last = 0
                continue
            key = slot["tag"]
            x = plan["nominees"][key]
            sites = set(x["removed"])
            count = slot["cuts"]
            length = len(sites) - len(start)
            if (
                not earlier < sites
                or type(count) is not int
                or not step < count <= e.DEPTH
                or not e.allowed(x, level)
                or not x["mass_mDa"] < last
                or not 2 * count <= length <= 10 * count
                or x["mass_mDa"] != e.START - 12_011 * length - 2016 * count
            ):
                raise ValueError("Invalid chain progression")
            used.add(key)
            last, step, earlier = x["mass_mDa"], count, sites
    for n in old.TARGETS:
        control = plan["matched"][str(100 - n)]
        a, b = control["regular"], control["free"]
        limit = control["limit_mDa"]
        if (
            prior["slots"]["ring"][str(n)]["tag"] != a
            or prior["nominees"][a]["mass_mDa"] != limit
            or type(control["eligible"]) is not int
            or control["eligible"] < 0
            or (not control["eligible"]) != (b is None)
        ):
            raise ValueError("Changed matched budget")
        if b is not None:
            if plan["nominees"][b]["mass_mDa"] > limit:
                raise ValueError("Exceeded regular mass")
            used.add(b)
    if used != set(plan["nominees"]) or used & set(prior["nominees"]):
        raise ValueError("Unexpected or repeated nominees")
    for k in used:
        item = plan["nominees"][k]
        e.units(item)
        old.stiffness(plan["rotated_A2"][k])
        if (
            item["carbon_sha256"] != k
            or e.stamp(item["removed"]) != k
            or item["mass_mDa"] != plan["roster"][k]["mass_mDa"]
        ):
            raise ValueError("Changed drawing or mass")


def summarize(plan, prior, reference, measurements):
    validate(plan, prior)
    if (
        reference["plan"] != plan["parent"]
        or set(reference["gears"]) != set(prior["roster"])
        or set(measurements) != set(plan["nominees"])
    ):
        raise ValueError("Wrong controls or results")
    baseline = old.display(prior, reference["gears"], e.BASE)
    if not baseline["passed"] or baseline["mass_mDa"] != e.START:
        raise ValueError("Changed initial success")
    path_scores, all_keys = {}, []
    for mode in e.PLANS:
        slots = plan["paths"][mode]["slots"]
        ids = [q["tag"] for q in slots.values() if q is not None]
        all_keys.extend(ids)
        winners = old.best(ids, measurements)
        readings = {
            level: old.display(plan, measurements, v["tag"]) if v else None
            for level, v in slots.items()
        }
        path_scores[mode] = dict(**winners, slots=readings)
    trimmed = old.best(all_keys, measurements)
    mass = trimmed["mass_mDa"]
    trimmed["saved_from_start_mDa"] = None if mass is None else e.START - mass
    matched = {}
    for cap, control in plan["matched"].items():
        a, b = control["regular"], control["free"]
        before = old.display(prior, reference["gears"], a)
        after = old.display(plan, measurements, b) if b else None
        if before["mass_mDa"] != control["limit_mDa"]:
            raise ValueError("Original mass mismatch")
        matched[cap] = dict(regular=before, free=after, difference=old.compare(before, after))
    return dict(baseline=baseline, trimmed=trimmed, paths=path_scores, matched=matched)


def grade(plan, prior, reference, records, fields, limits):
    raw = old.op.score(plan["roster"], records, fields, limits)
    return dict(**summarize(plan, prior, reference, raw["gears"]), all_drawings=raw)
