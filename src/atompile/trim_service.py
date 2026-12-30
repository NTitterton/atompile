"""Which surface trims survive a higher load without preconditioning?"""

from __future__ import annotations

from . import edge_trimming as e
from . import service_motion as parents

FIRST, LAST = 30, 39
COMMON = (32, 33, 34, 35, 37, 38, 39)
PRIMARY, PROBE = "weakest-31", "mean-30"
FIXED = (PRIMARY, PROBE)
LIMITS = dict(percent90=9 * e.STOCK // 10, matched=122328156, small=122000000)
MIDDLE, SLOT = parents.MIDDLE, parents.SLOT
motion, launches, SERVICES = parents.motion, parents.launches, parents.SERVICES
CONTROLS = ("free-92", "ring-90")


def label(policy, i):
    if policy not in e.PLANS or type(i) is not int or not FIRST <= i <= LAST:
        raise ValueError("Outside trim window")
    return f"{'both' if i in COMMON else policy}-{i}"


PATHS = {p: tuple(label(p, i) for i in range(FIRST, LAST + 1)) for p in e.PLANS}
NAMES = tuple(sorted(set().union(*PATHS.values())))


def settings(rule, base, parent):
    result = parents.settings(parent, base)
    drive = rule["drive"]
    if (
        rule["version"] != "trim-service-1"
        or rule["range"] != [FIRST, LAST]
        or rule["paths"] != list(e.PLANS)
        or rule["common"] != list(COMMON)
        or rule["unique"] != len(NAMES)
        or rule["profile"] != 963
        or rule["load_pN_nm"] != MIDDLE
        or rule["level"] != "middle"
        or rule["signed"] != 8
        or rule["original"] != e.BASE
        or rule["reference_mDa"] != e.STOCK
        or rule["limits_mDa"] != LIMITS
        or drive["required"] != list(FIXED)
        or drive["settings"] != parent["settings"]
        or drive["positions"] != motion.POSITIONS
        or drive["brake_pN_nm"] != MIDDLE
        or drive["launches_per_drawing"] != 256
        or set(drive["modes"]) != set(SERVICES)
    ):
        raise ValueError("Changed window or brake")
    return result


def inventory(plan, searches):
    """Verify the whole decision history before taking the committed slice."""
    if set(searches) != set(PATHS):
        raise ValueError("Missing search")
    drawings = {}
    for path, keys in PATHS.items():
        actions = searches[path]
        e.replay(plan, path, actions)
        current = e.first(plan)
        for i, row in enumerate(actions[:LAST], 1):
            current = e.next_body(current, row["options"][row["pick"]])
            if i >= FIRST and drawings.setdefault(keys[i - FIRST], current) != current:
                raise ValueError("Previously shared body has changed")
    if tuple(sorted(drawings)) != NAMES or len(
        {x["carbon_sha256"] for x in drawings.values()}
    ) != len(NAMES):
        raise ValueError("Missing or duplicate body")
    for keys in PATHS.values():
        masses = [drawings[k]["mass_mDa"] for k in keys]
        if (
            any(a <= b for a, b in zip(masses, masses[1:], strict=False))
            or not masses[0] > LIMITS["matched"] > LIMITS["small"] > masses[-1]
        ):
            raise ValueError("Unexpected path or range")
    return drawings


def controls(rule, parent, results, old, drawings):
    peers = parents.static(parent, results)
    if (
        peers["free-92"]["key"] != e.BASE
        or peers["free-92"]["mass_mDa"] != e.START
        or peers["ring-90"]["mass_mDa"] != LIMITS["matched"]
        or old["trimmed"]["lightest"] != [rule["winner"]]
        or drawings[PRIMARY]["carbon_sha256"] != rule["winner"]
    ):
        raise ValueError("Different controls or primary")
    at1000 = {}
    for path, key in zip(e.PLANS, FIXED, strict=True):
        q = old["paths"][path]["slots"]["90"]
        if (
            q["tag"] != drawings[key]["carbon_sha256"]
            or q["mass_mDa"] != drawings[key]["mass_mDa"]
            or not 0 <= q["directions"] <= q["returned"] <= 8
        ):
            raise ValueError("Different previous trim")
        at1000[key] = dict(passed=q["passed"], successes=q["directions"], returned=q["returned"])
    return dict(at1000=at1000, parents=peers)


def grade(profiles, prior, results):
    """Count shared drawings once, retain ties, and keep the two fixed probes."""
    if any(tuple(sorted(x)) != NAMES for x in (profiles, results)) or set(prior["at1000"]) != set(
        FIXED
    ):
        raise ValueError("Incomplete panel")
    passes = []
    for name in NAMES:
        q = results[name]
        if (
            q["mass_mDa"] != profiles[name]["mass_mDa"]
            or q["nominal_pN_nm"] != MIDDLE
            or any(type(q[k]) is not int for k in ("successes", "returned"))
            or not 0 <= q["successes"] <= q["returned"] <= 8
            or q["passed"] is not (q["successes"] == 8)
        ):
            raise ValueError("Changed static grade")
        if q["passed"]:
            passes.append(name)

    def leaders(keys):
        rows = list(keys)
        good = [k for k in rows if k in passes]
        light = min((profiles[k]["mass_mDa"] for k in good), default=None)
        return dict(
            tested=len(rows),
            passed=len(good),
            mass_mDa=light,
            lightest=[k for k in good if profiles[k]["mass_mDa"] == light],
        )

    all_gears = leaders(NAMES)
    light = all_gears["mass_mDa"]
    viable = prior["parents"]
    if (
        not viable["free-92"]["compliant"]
        or viable["free-92"]["mass_mDa"] != e.START
        or viable["ring-90"]["mass_mDa"] != LIMITS["matched"]
    ):
        raise ValueError("Different mass reference")
    return dict(
        primary=PRIMARY,
        passes=results[PRIMARY]["passed"],
        primary_saving_mDa=e.START - profiles[PRIMARY]["mass_mDa"],
        all=all_gears,
        paths={p: leaders(keys) for p, keys in PATHS.items()},
        budgets={
            k: leaders(n for n in NAMES if profiles[n]["mass_mDa"] <= v) for k, v in LIMITS.items()
        },
        controls=viable,
        savings_mDa={
            k: row["mass_mDa"] - light if light is not None else None for k, row in viable.items()
        },
        changes={
            k: {m: results[k][m] - prior["at1000"][k][m] for m in ("successes", "returned")}
            for k in FIXED
        },
        drive=sorted(set(FIXED).union(all_gears["lightest"])),
    )
