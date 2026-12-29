"""Check the highest permitted integer torque in a neighborhood of a linear prediction."""

from __future__ import annotations

import math

import numpy as np

from . import shared_states as state
from .gear_states import close

arc = state.test
design = state.design
EV = state.EV_TO_PN_NM
OFFSETS = (-1, 0, 1, 2)
SIGNS = (1, -1)
CENTERS = {"parent": 388, "reinforced": 409, "previous": 458}


def schedule(name):
    m = CENTERS[name]
    return tuple((m + off) * sign for off in OFFSETS for sign in SIGNS)


def allocations(plan, bounds):
    selected = {}
    for name, center in CENTERS.items():
        layout = plan["drawings"][name]["layouts"]["eight"]
        cert = bounds["gears"][name]["small"]["balanced"]
        nominal = layout["deflection_mdeg"]
        if (
            not math.isfinite(nominal)
            or not 20 <= center * nominal / 1000 <= 40 < (center + 1) * nominal / 1000
            or cert["highest_integer_pN_nm"] != center
            or layout["magnitude_pN"] > 1e-5
            or np.flatnonzero(design.weights(layout["shares"])).tolist() != [1, 2, 5, 6]
        ):
            raise ValueError("Changed weights or boundary")
        selected[name] = layout
    return selected


def check(z, x, shares, initial, data, entry):
    """Verify displacement, moments and reactions without relying on solver sort order."""
    n = entry["nominal_pN_nm"]
    if (
        type(n) is not int
        or n == 0
        or abs(n) > 1000
        or data.shape != (len(z), 6)
        or initial.shape != data.shape
        or not np.isfinite(data).all()
        or not np.isfinite(initial).all()
    ):
        raise ValueError("Unexpected load or state")
    hub, field = state.applied(z, x, shares)
    xyz, force = data[:, :3], data[:, 3:]
    if not np.array_equal(xyz[hub], x[hub]) or not np.array_equal(initial[hub, :3], x[hub]):
        raise ValueError("Moved support")
    delta = xyz - initial[:, :3]
    load = field * (n / EV)
    reaction = np.where(hub[:, None], -force, load)
    axes = design.projections(design.unit(z, x), delta)
    shift = float(axes @ design.weights(shares)) / design.CONVERT
    work = math.fsum(np.sum(delta * load, axis=1))
    close(work, shift * n / EV, 1e-12)
    stats = dict(
        shift=shift,
        axial_pN_nm=float(np.cross(xyz, load)[:, 2].sum() * EV),
        max_departure_A=float(np.linalg.norm(delta, axis=1).max()),
        max_relaxation_A=float(np.linalg.norm(xyz - x, axis=1).max()),
        free_norm_eV_A=float(np.linalg.norm((force + load)[~hub])),
        internal_net_eV_A=float(np.linalg.norm(force.sum(0))),
        internal_moment_eV=float(np.linalg.norm(np.cross(xyz, force).sum(0))),
        balance_eV_A=float(np.linalg.norm(reaction.sum(0))),
        moment_error_pN_nm=float(np.linalg.norm(np.cross(xyz, reaction).sum(0)) * EV),
    )
    for key, val in stats.items():
        close(val, entry[key], 1e-12 if key == "shift" else 5e-8)
    net = (load.sum(0) * (10 * EV)).tolist()
    for measured, saved in zip(net, entry["external_force_pN"], strict=True):
        close(measured, saved, 1e-8)
    return dict(**stats, net_pN=net, readings_mdeg=axes.tolist(), work_eV=work)


def one(zero, entry, load, layout, limits):
    status = arc.point(entry, load, limits)
    target = layout["deflection_mdeg"] * abs(load) / 1000
    stopped = status == "stopped"
    if (entry["release"] is None) != stopped:
        raise ValueError("Missing return or unexpected continuation")
    answer = dict(
        load=load,
        status=status,
        estimate_mdeg=target,
        along_mdeg=None,
        actual_pN_nm=None,
        error_mdeg=None,
        back=None,
        returns=False,
        passed=False,
    )
    if stopped:
        return answer
    obs, audit = entry["record"], entry["audit"]
    axes = audit["readings_mdeg"]
    if len(axes) != 8 or len(audit["net_pN"]) != 3 or not all(math.isfinite(t) for t in axes):
        raise ValueError("Invalid measurements")
    close(design.weights(layout["shares"]) @ axes, obs["shift"] * design.CONVERT, 1e-8)
    close(audit["work_eV"], obs["shift"] * load / EV, 1e-11)
    for value, base in zip(audit["net_pN"], layout["net_pN"], strict=True):
        close(value, base * load / 1000, 1e-8)
    back = arc.recovery.decision(entry["release"], limits)
    if back["status"] != "stopped":
        end = entry["release"]
        detail = end["audit"]
        close(detail["loaded_shift"], obs["shift"], 1e-12)
        close(detail["change_eV"], end["record"]["energy_eV"] - zero["energy_eV"], 1e-10)
        close(detail["release_drop_eV"], obs["energy_eV"] - end["record"]["energy_eV"], 1e-10)
    angle = obs["shift"] * design.CONVERT * (1 if load > 0 else -1)
    ok = status == "resolved"
    returned = bool(ok and back["passes"][1])
    return answer | dict(
        along_mdeg=angle,
        actual_pN_nm=obs["axial_pN_nm"],
        back=back,
        returns=returned,
        error_mdeg=angle - target if ok else None,
        passed=returned and arc.BAND[0] <= angle <= arc.BAND[1],
    )


def session(key, record, layout, limits):
    if (
        record["name"] != key
        or record["shares"] != layout["shares"]
        or set(record["loads"]) != {str(n) for n in schedule(key)}
    ):
        raise ValueError("Changed experiment")
    zero = record["zero"]
    if arc.point(zero, 0, limits) != "resolved":
        raise ValueError("Invalid common zero")
    outcomes = {}
    errors = []
    for offset in OFFSETS:
        n = CENTERS[key] + offset
        sub = [
            one(zero["record"], record["loads"][str(n * v)], n * v, layout, limits) for v in SIGNS
        ]
        ok = all(row["returns"] for row in sub)
        valid = all(row["status"] == "resolved" for row in sub)
        errors.extend(r["error_mdeg"] for r in sub if r["error_mdeg"] is not None)
        maximum = max(r["along_mdeg"] for r in sub) if valid else None
        outcomes[n] = dict(
            nominal_pN_nm=n,
            directions=sub,
            maximum_mdeg=maximum,
            passes=all(r["passed"] for r in sub),
            too_far=ok and maximum > 40,
        )
    center = CENTERS[key]
    passing = [n for n, row in outcomes.items() if row["passes"]]
    return dict(
        predicted=center,
        confirmed=outcomes[center]["passes"] and outcomes[center + 1]["too_far"],
        settings={str(n): r for n, r in outcomes.items()},
        passing=passing,
        valid=len(errors),
        max_error_mdeg=max(map(abs, errors), default=None),
        measured_max_pN_nm=max(passing, default=None),
    )


def grades(plan, bounds, entries, limits):
    layouts = allocations(plan, bounds)
    if set(entries) != set(CENTERS):
        raise ValueError("Missing gear")
    data = {}
    for name, record in entries.items():
        if record["zero"]["record"]["state_sha256"] != plan["sources"][name]["zero"]:
            raise ValueError("Different unloaded state")
        data[name] = session(name, record, layouts[name], limits)
    attempts = [r for s in data.values() for g in s["settings"].values() for r in g["directions"]]
    return dict(
        bodies=data,
        confirmed=sum(r["confirmed"] for r in data.values()),
        tested=len(attempts),
        resolved=sum(r["status"] == "resolved" for r in attempts),
        returns=sum(r["returns"] for r in attempts),
        passed=sum(r["passed"] for r in attempts),
    )
