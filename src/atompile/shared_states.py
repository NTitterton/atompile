"""Independent work, support and return checks for simultaneous free-rim loads."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import rim_recovery as release
from . import shared_load as design
from .brake import EV_TO_PN_NM
from .gear_states import close

test = design.rim_arcs
SIGNS = (1000, -1000)
KEYS = tuple((name, k) for name in design.BODIES for k in design.LAYOUTS)


def applied(z, x, shares):
    hub = design.free_states.field(z, x, 0)[0]
    f = np.einsum("i,ijk->jk", design.weights(shares), design.unit(z, x))
    close(float(np.cross(x, f).sum(axis=0)[2]), 1.0, 1e-12)
    if f[hub].any() or f[z == 1].any():
        raise ValueError("Unexpected applied load")
    return hub, f


def check(z, x, shares, before, data, obs):
    """Independently reduce all measured fields in the original site order."""
    if (
        data.shape != (len(z), 6)
        or x.shape != before.shape
        or not np.isfinite(before).all()
        or not np.isfinite(data).all()
        or obs["nominal_pN_nm"] not in (*test.LOADS, 0)
    ):
        raise ValueError("Wrong torque or state")
    fixed, unit = applied(z, x, shares)
    y, f = data[:, :3], data[:, 3:]
    if not np.array_equal(x[fixed], y[fixed]) or not np.array_equal(x[fixed], before[fixed]):
        raise ValueError("Moved hub")
    load = obs["nominal_pN_nm"]
    force = (load / EV_TO_PN_NM) * unit
    external = np.where(fixed[:, None], -f, force)
    fields = design.unit(z, x)
    readings = design.projections(fields, y - before)
    shift = float(design.weights(shares) @ readings) / design.CONVERT
    work = math.fsum(np.sum(force * (y - before), axis=1))
    close(work, shift * load / EV_TO_PN_NM, 1e-12)
    close(shift, obs["shift"], 1e-12)
    torque = float(np.cross(y, force)[:, 2].sum()) * EV_TO_PN_NM
    close(torque, obs["axial_pN_nm"], 1e-7)
    net = force.sum(axis=0) * 10 * EV_TO_PN_NM
    for old, value in zip(obs["external_force_pN"], net, strict=True):
        close(old, value, 1e-8)
    proof = dict(
        max_departure_A=float(np.max(np.linalg.norm(y - before, axis=1))),
        max_relaxation_A=float(np.max(np.linalg.norm(y - x, axis=1))),
        free_norm_eV_A=float(np.linalg.norm((f + force)[~fixed])),
        internal_net_eV_A=float(np.linalg.norm(f.sum(axis=0))),
        internal_moment_eV=float(np.linalg.norm(np.cross(y, f).sum(axis=0))),
        balance_eV_A=float(np.linalg.norm(external.sum(axis=0))),
        moment_error_pN_nm=float(np.linalg.norm(np.cross(y, external).sum(axis=0)) * EV_TO_PN_NM),
    )
    for k, xval in proof.items():
        close(obs[k], xval, 5e-8)
    return dict(
        **proof,
        work_eV=work,
        shift=shift,
        axial_pN_nm=torque,
        net_pN=net.tolist(),
        readings_mdeg=readings.tolist(),
        largest_mdeg=float(np.max(np.abs(readings))),
    )


def off(z, zero, loaded, final, original, holding, removed, checks, shares, x):
    """Shifts in a release record refer to the loaded state, not the original zero."""
    if removed["nominal_pN_nm"] != 0 or original["nominal_pN_nm"] != 0:
        raise ValueError("Expected unloaded endpoints")
    start, mid, end = zero[:, :3], loaded[:, :3], final[:, :3]
    measured = design.projections(design.unit(z, x), end - start)
    rem = float(design.weights(shares) @ measured) / design.CONVERT
    close(holding["shift"] + checks["shift"], rem, 1e-11)
    return dict(
        loaded_shift=holding["shift"],
        released_shift=rem,
        change_eV=removed["energy_eV"] - original["energy_eV"],
        release_drop_eV=holding["energy_eV"] - removed["energy_eV"],
        loaded=release.displacements(z, start, mid),
        unloaded=release.displacements(z, start, end),
        check=checks,
    )


def one(values, prediction, limits):
    if set(values["loads"]) != {str(s) for s in SIGNS} or values["shares"] != prediction["shares"]:
        raise ValueError("Changed load plan")
    zero = values["zero"]
    if test.point(zero, 0, limits) != "resolved":
        raise ValueError("Unresolved original equilibrium")
    details = []
    w = design.weights(values["shares"])
    for v in SIGNS:
        entry = values["loads"][str(v)]
        grade = test.decision(zero["record"], True, entry, v, limits)
        checks = entry["audit"]
        if checks:
            a = checks["readings_mdeg"]
            if len(a) != 8 or not all(math.isfinite(x) for x in a):
                raise ValueError("Wrong sector responses")
            close(max(map(abs, a)), checks["largest_mdeg"], 1e-9)
            close(w @ a, checks["shift"] * design.CONVERT, 1e-8)
            close(checks["work_eV"], checks["shift"] * v / EV_TO_PN_NM, 1e-11)
            for value, target in zip(checks["net_pN"], prediction["net_pN"], strict=True):
                close(value, v * target / 1000, 1e-8)
            grade["largest_mdeg"] = checks["largest_mdeg"]
            grade["sectors_mdeg"] = a
        grade["error_mdeg"] = (
            grade["along_mdeg"] - prediction["deflection_mdeg"] if grade["valid"] else None
        )
        details.append(grade)
    good = all(t["valid"] for t in details)
    return dict(
        shares=values["shares"],
        net_pN=prediction["magnitude_pN"],
        predicted_mdeg=prediction["deflection_mdeg"],
        directions=details,
        passed=all(t["passed"] for t in details),
        returned=all(t["returns"] for t in details),
        maximum_mdeg=max(t["along_mdeg"] for t in details) if good else None,
        peak_sector_mdeg=max(t["largest_mdeg"] for t in details) if good else None,
        mean_mdeg=sum(t["along_mdeg"] for t in details) / 2 if good else None,
    )


def results(plan, records, limits):
    if set(records) != {n + "." + k for n, k in KEYS}:
        raise ValueError("Incomplete shared load tests")
    tests = {name: {} for name in design.BODIES}
    outcomes = []
    for name, k in KEYS:
        task = records[name + "." + k]
        if task["zero"]["record"]["state_sha256"] != plan["sources"][name]["zero"]:
            raise ValueError("Different reference pose")
        pred = plan["drawings"][name]["layouts"][k]
        row = one(task, pred, limits)
        tests[name][k] = row
        outcomes.extend(row["directions"])
    scores = {}
    for name in tests:
        scores[name] = {}
        for optimized, fixed in (("four", "cross"), ("eight", "uniform")):
            x, y = (tests[name][mode]["maximum_mdeg"] for mode in (optimized, fixed))
            scores[name][optimized] = None if x is None or y is None else x - y
    differences = [row["error_mdeg"] for row in outcomes if row["valid"]]
    return dict(
        primary=tests["reinforced"]["uniform"]["passed"],
        outcomes=tests,
        differences_mdeg=scores,
        status=dict(Counter(row["status"] for row in outcomes)),
        loads=len(outcomes),
        valid=len(differences),
        releases=sum(v["back"] is not None and v["back"]["status"] != "stopped" for v in outcomes),
        returns=sum(v["returns"] for v in outcomes),
        in_band=sum(v["in_band"] for v in outcomes),
        passed=sum(v["passed"] for v in outcomes),
        maximum_error_mdeg=max(map(abs, differences), default=None),
        mean_abs_error_mdeg=sum(map(abs, differences)) / len(differences) if differences else None,
    )
