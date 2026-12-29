"""Score the local work and return of load-bearing sectors without the simulator."""

from __future__ import annotations

import math
from collections import Counter

from . import rim_recovery as recovery
from . import sector_flex as flex
from .gear_states import close

BODIES = ("parent", "reinforced", "previous")
BAND = (20, 40)
ARCS = tuple(range(8))
LOADS = flex.LOADS[1:]


def point(entry, nominal, limits):
    """Validate a zero or loaded state. Displacements refer to one common zero."""
    record, proof = entry["record"], entry["audit"]
    if entry["failure"] is not None:
        if record is not None or proof is not None or not entry["failure"]:
            raise ValueError("Unexpected partial point")
        return "stopped"
    if record["nominal_pN_nm"] != nominal or any(
        not flex.real(proof[k]) or not 0 <= proof[k] <= 2e-6 for k in ("delta_eV", "delta_eV_A")
    ):
        raise ValueError("Different load or audit failure")
    close(proof["shift"], record["shift"], 1e-12)
    close(proof["axial_pN_nm"], record["axial_pN_nm"], 5e-8)
    if not nominal and (record["shift"] or record["axial_pN_nm"]):
        raise ValueError("Unexpected reference displacement")
    bad, broken = flex.faults(record, limits)
    return "unresolved" if bad else "damaged" if broken else "resolved"


def decision(zero, zero_ok, entry, nominal, limits):
    """A stop never silently removes its sign or the other sign from an arc."""
    if nominal not in LOADS:
        raise ValueError("Unspecified torque")
    status = point(entry, nominal, limits)
    empty = status == "stopped"
    if empty != (entry["release"] is None) or (not empty and zero is None):
        raise ValueError("Inconsistent release assignment")
    end = entry["release"]
    back = recovery.decision(end, limits) if end else None
    row = entry["record"]
    valid = zero_ok and status == "resolved"
    delta = None
    if row is not None:
        delta = math.degrees(row["shift"]) * 1000 * (1 if nominal > 0 else -1)
    if back and back["status"] != "stopped":
        proof = end["audit"]
        close(proof["loaded_shift"], row["shift"], 1e-12)
        close(proof["change_eV"], end["record"]["energy_eV"] - zero["energy_eV"], 1e-10)
        close(proof["release_drop_eV"], row["energy_eV"] - end["record"]["energy_eV"], 1e-10)
    returned = bool(valid and back and back["passes"][1])
    in_band = valid and BAND[0] <= delta <= BAND[1]
    return dict(
        load=nominal,
        status=status,
        valid=valid,
        along_mdeg=delta,
        actual_pN_nm=row["axial_pN_nm"] if row else None,
        back=back,
        returns=returned,
        in_band=in_band,
        passed=returned and in_band,
    )


def judge(entry, limits):
    zero = entry["zero"]
    rows = entry["loads"]
    state = point(zero, 0, limits)
    if set(rows) != {f"{j}.{v}" for j in ARCS for v in LOADS}:
        raise ValueError("Missing load")
    arcs = {}
    for j in ARCS:
        section = [rows[f"{j}.{v}"] for v in LOADS]
        actions = [
            decision(zero["record"], state == "resolved", point, v, limits)
            for point, v in zip(section, LOADS, strict=True)
        ]
        stiffness = None
        if state != "stopped" and all(v["status"] != "stopped" for v in actions):
            stiffness = flex.stiffness([zero["record"]] + [u["record"] for u in section], limits)
        main = [v for v in actions if abs(v["load"]) == 1000]
        arcs[str(j)] = dict(
            steps=actions,
            stiffness=stiffness,
            returns=all(v["returns"] for v in main),
            band=all(v["in_band"] for v in main),
            passed=all(v["passed"] for v in main),
        )
    counts = {}
    for magnitude in flex.LEVELS:
        steps = [
            v for group in arcs.values() for v in group["steps"] if abs(v["load"]) == magnitude
        ]
        valid = [v for v in steps if v["valid"]]
        angles = [v["along_mdeg"] for v in valid]
        moments = [abs(v["actual_pN_nm"]) for v in valid]
        counts[str(magnitude)] = dict(
            status=dict(Counter(v["status"] for v in steps)),
            signed=len(steps),
            valid=len(valid),
            returns=sum(v["returns"] for v in steps),
            minimum_mdeg=min(angles, default=None),
            maximum_mdeg=max(angles, default=None),
            minimum_pN_nm=min(moments, default=None),
            maximum_pN_nm=max(moments, default=None),
        )
    complete = sum(arc["passed"] for arc in arcs.values())
    return dict(
        zero=state,
        arcs=arcs,
        summary=counts,
        recovery=sum(arc["returns"] for arc in arcs.values()),
        band=sum(arc["band"] for arc in arcs.values()),
        passing=complete,
        passed=complete == len(ARCS),
    )


def report(records, limits):
    if set(records) != set(BODIES):
        raise ValueError("Unexpected drawing")
    grades = {k: judge(records[k], limits) for k in BODIES}
    changes = {}
    for base in ("parent", "previous"):
        out = {}
        for j in ARCS:
            pair = [grades[k]["arcs"][str(j)]["stiffness"] for k in (base, "reinforced")]
            if not all(x and x["status"] == "resolved" for x in pair):
                out[str(j)] = None
            else:
                before, after = [x["pairs"] for x in pair]
                out[str(j)] = {
                    str(t): after[str(t)]["secant_pN_nm"] / before[str(t)]["secant_pN_nm"] - 1
                    for t in flex.LEVELS
                }
        changes[base] = out
    return dict(grades=grades, secant_change=changes)
