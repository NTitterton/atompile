"""Link explicitly matched rigid motion and static compliance without fitting either test."""

from __future__ import annotations

import math
from itertools import product

from . import five_loads as power
from . import small_rim as rim

NAMES = ("light", "CD", "stiff")
MOUNTS = ("fixed", "closer")


def choose(plan, cfg):
    """Only composition, geometry and the original spring ranking enter the choice."""
    candidates = {}
    for uid, r in plan["finalists"].items():
        mass = r["mass_mDa"]
        distances = [r[name] for name in ("shaft_A", "combined_A", "interior_A")]
        limit = cfg["maximum_shift_A"]
        if (
            type(mass) is not int
            or mass <= 0
            or not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in distances)
            or r["near_shaft"] is not (r["shaft_A"] <= limit)
        ):
            raise ValueError("Invalid geometry screening result")
        if (
            1000 * mass <= cfg["budget_per_thousand"] * cfg["reference_pair_mDa"]
            and max(distances) <= limit
        ):
            if r["error"] is not None or not math.isfinite(r["spring_A2"]) or r["spring_A2"] <= 0:
                raise ValueError("Missing spring estimate")
            candidates[uid] = r
    reference = plan["controls"]["--CD-"]
    new = set(candidates).difference(plan["controls"].values())
    if reference not in candidates or not new:
        raise ValueError("No matched compact challenge")

    def key(uid, mass_first=True):
        r = candidates[uid]
        values = r["mass_mDa"], -r["spring_A2"]
        return (*(values if mass_first else values[::-1]), r["shaft_A"], uid)

    light = min(new, key=key)
    stiff = min(new, key=lambda k: key(k, False))
    if light == stiff:
        raise ValueError("Expected distinct challengers")
    return dict(
        eligible=len(candidates),
        novel=len(new),
        selected=dict(light=light, CD=reference, stiff=stiff),
    )


def measurements(plan, spec, launches):
    drawings = plan["drawings"]
    if set(drawings) != set(NAMES) or any(
        set(d["mounts"]) != set(MOUNTS) for d in drawings.values()
    ):
        raise ValueError("Incomplete compact lineup")
    points = rim.observations(drawings, spec, plan["load_pN_nm"], launches)
    coarse, fine = sorted(spec["panels"], key=spec["panels"].get, reverse=True)
    answers = {}
    passed = {}
    for uid, mount, duty in product(NAMES, MOUNTS, power.SERVICES):
        drives = spec["drivers"] if duty == "both" else (duty,)
        cases = list(product(spec["tooth_indices"], drives, spec["conditions"]))
        result, mask = rim.service(
            *({k: points[uid, mount, v][k] for k in cases} for v in (coarse, fine))
        )
        if result["starts"] != (64 if duty == "both" else 32):
            raise ValueError("Wrong compact launch count")
        answers.setdefault(uid, {}).setdefault(mount, {})[duty] = result
        passed[uid, mount, duty] = mask
    for (uid, mount, duty), mask in passed.items():
        row = answers[uid][mount][duty]
        if mount == "closer":
            row["vs_fixed"] = rim.compare(passed[uid, "fixed", duty], mask)
        if uid != "CD":
            row["vs_reference"] = rim.compare(passed["CD", mount, duty], mask)
    return answers


def joined(plan, response, motion):
    if set(motion) != set(NAMES) or set(plan["drawings"]) != set(NAMES):
        raise ValueError("Unmatched studies")
    rows = {}
    for uid in NAMES:
        geom = plan["drawings"][uid]
        elastic = response[geom["carbon_sha256"]]
        state = elastic["status"]
        if (
            state not in {"failed", "passed", "unresolved"}
            or elastic["mass_mDa"] != geom["mass_mDa"]
            or elastic["shaft_A"] != geom["shaft_A"]
            or not elastic["within_budget"]
            or not elastic["near_shaft"]
        ):
            raise ValueError("Different gear or unknown compliance ruling")
        rows[uid] = dict(
            mass_mDa=geom["mass_mDa"], compliance=state, peak_mdeg=elastic["peak_mdeg"], mounts={}
        )
        for m in MOUNTS:
            passing = rows[uid]["mounts"][m] = {}
            for duty in power.SERVICES:
                trial = motion[uid][m][duty]
                torque = trial["guaranteed_pN_nm"]
                n = 64 if duty == "both" else 32
                if (
                    trial["starts"] != n
                    or not 0 <= trial["passing_both"] <= n
                    or (trial["passing_both"] == n) != trial["qualified"]
                    or trial["qualified"] != (torque is not None)
                    or (torque is not None and not math.isfinite(torque))
                ):
                    raise ValueError("Inconsistent rigid assessment")
                passing[duty] = torque if state == "passed" else None
            if (passing["both"] is not None) != all(
                passing[k] is not None for k in ("speed", "torque")
            ):
                raise ValueError("Both motors must work at the same mounting")
            if passing["both"] is not None and passing["both"] != min(
                passing["speed"], passing["torque"]
            ):
                raise ValueError("Different limiting motor")

    winners = {}
    for duty in power.SERVICES:
        contenders = [
            (r["mounts"][m][duty], name, m)
            for name, r in rows.items()
            for m in MOUNTS
            if r["mounts"][m][duty] is not None
        ]
        floor = max((v for v, _, _ in contenders), default=None)
        winners[duty] = dict(
            eligible_mountings=len(contenders),
            guaranteed_pN_nm=floor,
            designs=[[k, m] for v, k, m in contenders if v == floor],
        )
    return dict(drawings=rows, winners=winners)
