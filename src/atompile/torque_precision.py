"""Check sensitivity of the 409 pN nm split to convergence of the free forces."""

from __future__ import annotations

import math

from . import rim_thresholds as trial
from .gear_states import close

LOADS = (408, -408, 409, -409, 410, -410)
RESTART = (409, -409)
TARGETS = {"tight": 1e-8, "final": 1e-9, "fresh": 1e-9}
NAME = "reinforced"


def schedule():
    return {k: RESTART if k == "fresh" else (0, *LOADS) for k in TARGETS}


def parent(which, n):
    if which == "fresh":
        return "final.0"
    return ("source" if which == "tight" else "tight") + "." + str(n)


def inside(v):
    return trial.arc.BAND[0] <= v <= trial.arc.BAND[1]


def resolved(point, n, target, limits):
    status = trial.arc.point(point, n, limits)
    if status == "stopped":
        return status
    row = point["record"]
    proof = point["audit"]
    residual = row["solver"]["refine"]["residual_eV_A"]
    if (
        type(row["nominal_pN_nm"]) is not int
        or not math.isfinite(residual)
        or residual < 0
        or not math.isfinite(row["free_norm_eV_A"])
        or row["free_norm_eV_A"] < 0
    ):
        raise ValueError("Invalid residual")
    close(row["free_norm_eV_A"], proof["free_norm_eV_A"], 1e-11)
    if status == "resolved" and max(residual, row["free_norm_eV_A"]) > target:
        return "unresolved"
    return status


def earlier(raw):
    keep = raw[NAME]
    return {"source." + str(n): keep["loads"][str(n)] if n else keep["zero"] for n in (0, *LOADS)}


def reduce_points(records, initial, limits):
    required = {which + "." + str(n) for which, items in schedule().items() for n in items}
    if set(records) != required:
        raise ValueError("Missing cases")
    known = earlier(initial)
    for key, value in records.items():
        if key in known:
            raise ValueError("Repeated case")
        known[key] = value
    rows = {}
    for which, items in schedule().items():
        target = TARGETS[which]
        zero = known[("final" if which == "fresh" else which) + ".0"]
        zero_status = resolved(zero, 0, target, limits)
        for n in items:
            tag = which + "." + str(n)
            row = known[tag]
            base = known[parent(which, n)]
            status = resolved(row, n, target, limits)
            if base["record"] is None or (n and zero["record"] is None):
                if status != "stopped" or row["failure"] != "missing prerequisite":
                    raise ValueError("Unavailable prerequisite")
            elif row["source"] != base["record"]["state_sha256"] or (
                n and row["zero"] != zero["record"]["state_sha256"]
            ):
                raise ValueError("Different initial configuration")
            old = known["source." + str(n)]["record"]
            sign = 1 if n >= 0 else -1
            before = sign * old["shift"] * trial.design.CONVERT
            record = row["record"]
            norm = None if record is None else record["free_norm_eV_A"]
            angle = None if record is None else sign * record["shift"] * trial.design.CONVERT
            eligible = n != 0 and status == "resolved" and zero_status == "resolved"

            rows[tag] = dict(
                load=n,
                target_eV_A=target,
                status=status,
                reference=zero_status,
                norm_eV_A=norm,
                angle_mdeg=angle,
                original_mdeg=before,
                change_mdeg=angle - before if eligible else None,
                upper_margin_mdeg=40 - angle if eligible else None,
                inside=inside(angle) if eligible else None,
                same=inside(angle) == inside(before) if eligible else None,
            )
    subset = [v for v in rows.values() if v["load"]]
    differences = [abs(v["change_mdeg"]) for v in subset if v["same"] is not None]
    comparisons = {}
    for n in RESTART:
        x = rows["final." + str(n)]
        y = rows["fresh." + str(n)]
        comparisons[str(n)] = (
            None
            if x["inside"] is None or y["inside"] is None
            else y["angle_mdeg"] - x["angle_mdeg"]
        )
    return dict(
        cases=len(records),
        resolved=sum(v["status"] == "resolved" for v in rows.values()),
        tested=len(subset),
        compared=len(differences),
        preserved=sum(v["same"] is True for v in subset),
        maximum_change_mdeg=max(differences, default=None),
        restart_minus_refined_mdeg=comparisons,
        rows=rows,
    )
