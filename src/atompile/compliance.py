"""Score a prescribed load and release cycle from the saved static readings."""

from __future__ import annotations

from math import isfinite


def number(x):
    if type(x) not in (int, float) or not isfinite(x):
        raise ValueError("Invalid scalar")
    return x


def nonnegative(x):
    if number(x) < 0:
        raise ValueError("Invalid magnitude")
    return x


def assess(cfg, rows):
    loads = cfg["load_pN_nm"]
    if [r["load_pN_nm"] for r in rows] != loads or [r["index"] for r in rows] != list(
        range(len(loads))
    ):
        raise ValueError("Changed loading schedule")
    zero = number(rows[0]["angle_mdeg"])
    if rows[0]["max_departure_A"] != 0:
        raise ValueError("Expected the initial unloaded state")
    low, high = cfg["band_mdeg"]
    invalid = []
    failed = []
    loaded = []
    angles = []
    motions = []
    for index, (load, r) in enumerate(zip(loads, rows, strict=True)):
        angle = number(r["angle_mdeg"]) - zero
        travel = nonnegative(r["max_departure_A"])
        errors = [
            ("force", nonnegative(r["mobile_norm_eV_A"]) > cfg["force_eV_A"]),
            ("torque", abs(number(r["holding_pN_nm"]) - load) > cfg["torque_error_pN_nm"]),
            ("balance", nonnegative(r["net_torque_eV_rad"]) > cfg["net_torque_eV_rad"]),
            ("resultant", nonnegative(r["net_force_eV_A"]) > cfg["net_force_eV_A"]),
            ("fresh force", nonnegative(r["repeat_force_eV_A"]) > cfg["fresh_max_change"]),
            ("fresh energy", nonnegative(r["repeat_energy_eV"]) > cfg["fresh_max_change"]),
            ("angle bound", abs(number(r["angle_mdeg"])) >= 500),
        ]
        invalid.extend([index, code] for code, bad in errors if bad)
        for code in ("inner", "lost_bonds"):
            if nonnegative(r["contacts"][code]) > 0:
                failed.append([index, code])
        if load:
            deflection = angle if load > 0 else -angle
            loaded.append(deflection)
            if not low <= deflection <= high:
                failed.append([index, "deflection"])
        elif index:
            angles.append(abs(angle))
            motions.append(travel)
            if abs(angle) > cfg["return_mdeg"]:
                failed.append([index, "rotation"])
            if travel > cfg["return_site_A"]:
                failed.append([index, "site"])
    return dict(
        status="unresolved" if invalid else "failed" if failed else "passed",
        invalid=invalid,
        failed=failed,
        loaded_mdeg=loaded,
        return_mdeg=angles,
        return_site_A=motions,
    )


def leaders(cfg, plan, results):
    if set(results) != set(cfg["bodies"]):
        raise ValueError("Missing machine")
    out = {}
    for budget in cfg["limit_percent"]:
        candidates = []
        counts = {"passed": 0, "failed": 0, "unresolved": 0}
        for order, name in enumerate(cfg["bodies"]):
            drawing = plan["drawings"][name]
            if budget not in drawing["budgets"]:
                continue
            status = results[name]["status"]
            if status not in counts:
                raise ValueError("Unknown response")
            counts[status] += 1
            if status == "passed":
                candidates.append((drawing["mass_mDa"], order, name))
        ranking = [dict(body=k, mass_mDa=m) for m, _, k in sorted(candidates)]
        out[str(budget)] = dict(
            counts=counts, ranking=ranking, lightest=ranking[0] if ranking else None
        )
    return out
