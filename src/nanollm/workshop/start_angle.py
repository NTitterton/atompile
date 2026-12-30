"""Set the follower while the driver is held. Release both rotors from rest."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from atompile import start_angle as rules
from nanollm.gears import duty, dynamics
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.transmission import torque

from . import five_loads as f


def angles(mesh, span, axial, clock, scale):
    """Compute the full unloaded basin and five independent static seats."""
    dev = np.linspace(-0.35, 0.35, 701)
    field = mesh.contacts(mesh.poses(0, clock + dev, span, axial), scale=scale)
    where, missing = {}, {}
    for value in rules.LEVELS:
        try:
            where[value] = dynamics.initialize(
                mesh, span, axial, clock, value / EV_TO_PN_NM, scale, field=field
            )
        except ValueError as exc:
            if str(exc) not in duty.UNSEATED:
                raise
            where[value] = None
            missing[str(value)] = str(exc)
    return where, missing


def geometry(mesh, span, axial, clock, scale):
    where, missing = angles(mesh, span, axial, clock, scale)
    paths = {}
    for method, start in product(rules.METHODS, rules.COLD):
        last = rules.target(where, method, start)
        if last is None or last.hex() in paths:
            continue
        sweep = np.linspace(where[0], last, rules.SAMPLES)
        check = mesh.contacts(mesh.poses(0, clock + sweep, span, axial), scale=scale)
        paths[last.hex()] = check.tolist()
    view = {"equilibria": [where[x] for x in rules.LEVELS], "missing": missing, "paths": paths}
    inspect(view)
    return view


def inspect(view):
    """Recalculate every setup grade from the public contact scans."""
    if set(view) != {"equilibria", "missing", "paths"}:
        raise ValueError("Changed preparation fields")
    where = dict(zip(rules.LEVELS, view["equilibria"], strict=True))
    missing = {str(k) for k, v in where.items() if v is None}
    if missing != set(view["missing"]) or not set(view["missing"].values()) <= set(duty.UNSEATED):
        raise ValueError("Missing seat without a solver reason")
    result = {}
    expected = set()
    for method, start in product(rules.METHODS, rules.COLD):
        end = rules.target(where, method, start)
        scan = None
        if end is not None:
            expected.add(end.hex())
            scan = view["paths"].get(end.hex())
            if scan is None or scan[0] != view["paths"][where[0].hex()][0]:
                raise ValueError("The setup path must start at the unloaded seat")
        prep = rules.preparation(where[0], end, scan)
        result[method, start] = (end, prep)
    if set(view["paths"]) != expected:
        raise ValueError("An arc does not correspond to a prescribed release position")
    return result


def signature(trace, result):
    """Locate the peak reaction without retaining the complete high-frequency trace."""
    if trace is None:
        return None
    fx, fy, fz = trace[:, 7:10].T
    sq = fx * fx + fy * fy + fz * fz
    i = int(np.argmax(sq))
    if (
        not np.equal(trace[0, [1, 3, 4, 5]], 0).all()
        or not math.isclose(trace[0, 13], result["initial_phase_teeth"], abs_tol=1.0e-12, rel_tol=0)
        or float(np.sqrt(sq[i]) * EV_PER_ANGSTROM_TO_NN) != result["peak_reaction_nn"]
    ):
        raise ValueError("Different initial condition or support force")
    return dict(
        step=i,
        time_ps=float(trace[i, 0]),
        initial_eV=float(trace[0, 6]),
        initial_gap=float(trace[0, 12]),
        peak_gap=float(trace[i, 12]),
    )


def release(mesh, control, phase):
    """Reuse the unmodified integrator and brake settings. Change only the release angle."""
    if control["cold"] is not True or control["gain"] != 1.0:
        raise ValueError("Expected the original cold start")
    if phase is None:
        return None
    initial = {
        k: control[k]
        for k in (
            "version",
            "request",
            "span_angstrom",
            "axial_angstrom",
            "clock",
            "cold",
            "pitches",
            "dt_ps",
            "requested_steps",
            "torque_pn_nm",
            "gain",
            "target_driver_rad_ps",
            "ratio",
            "driver_inertia_ev_ps2",
            "follower_inertia_ev_ps2",
            "drag_ev_ps",
            "ideal_work_ev",
        )
    }
    initial["initial_phase_teeth"] = phase
    dt = initial["dt_ps"]
    ib = initial["follower_inertia_ev_ps2"]
    p = mesh.follower.period
    params = [
        initial["span_angstrom"],
        initial["axial_angstrom"],
        initial["request"]["scale"],
        mesh.driver.period,
        p,
        math.pi + p * (initial["clock"] + 0.5),
        phase,
        dt,
        initial["driver_inertia_ev_ps2"],
        ib,
        math.exp(-dt * initial["drag_ev_ps"] / ib),
        initial["torque_pn_nm"] / EV_TO_PN_NM,
        0.0,
        0.0,
    ]
    trace = torque.integrate(mesh, params, initial["requested_steps"])
    result = {**initial, **torque.metrics(trace, initial)}
    return dict(result=result, peak=signature(trace, result))


def measure(rig, case, mode, start):
    pair, mount, req = f.rows.setup(rig, case, mode)
    mesh, span, axial, clock = duty.prepare(pair, mount, req)
    scan = geometry(mesh, span, axial, clock, req.scale)
    choices = inspect(scan)
    control, trace = torque.run(pair, mount, req, pitches=mode["pitches"], cold=True, record=True)
    base = dict(result=control, peak=signature(trace, control))
    del trace
    if control.get("initial_phase_teeth") != choices["unloaded", start][0]:
        raise ValueError("Different neutral seat")
    rows = {}
    for method in rules.METHODS:
        phase, _ = choices[method, start]
        row = base if method == "unloaded" else release(mesh, control, phase)
        if row is not None:
            f.rows.check(rig, case, mode, "torque", row["result"])
        rows[method] = row
    return dict(scan=scan, rows=rows)


def check_one(rig, case, step, start, settings, scan, rows, original):
    """Require the exact recorded control, common setup scans and the same brake."""
    if set(rows) != set(rules.METHODS) or start not in rules.COLD or not case["cold"]:
        raise ValueError("Wrong cold start or position lineup")
    if f.c.encode(rows["unloaded"]["result"]) != f.c.encode(original):
        raise ValueError("Control does not reproduce the earlier start")
    if original["status"] == "unseated":
        raise ValueError("Missing previously measured start")
    n = rig.position
    tooth, _, clock = rules.motion.indices(n)
    if case["start"] != tooth or original["clock"] != clock:
        raise ValueError("Incorrect starting tooth")
    out = {}
    mode = f.mode(step)
    choices = inspect(scan)
    for method, row in rows.items():
        angle, prep = choices[method, start]
        if angle is None:
            if row is not None:
                raise ValueError("Unexpected launch without a seat")
            out[method] = rules.adjusted(prep, None)
            continue
        if row is None or set(row) != {"result", "peak"}:
            raise ValueError("Missing outcome")
        data, hit = row["result"], row["peak"]
        f.rows.check(rig, case, mode, "torque", data)
        field = scan["paths"][angle.hex()][-1]
        if (
            data["initial_phase_teeth"] != angle
            or data["clock"] != clock
            or set(data) != set(original)
            or set(hit) != {"step", "time_ps", "initial_eV", "initial_gap", "peak_gap"}
            or type(hit["step"]) is not int
            or not 0 <= hit["step"] <= data["steps"]
            or hit["time_ps"] != hit["step"] * data["dt_ps"]
            or hit["peak_gap"] < data["min_r_over_sigma"]
            or not math.isclose(hit["initial_eV"], field[0], rel_tol=0, abs_tol=1e-7)
            or not math.isclose(hit["initial_gap"], field[7], rel_tol=0, abs_tol=1e-8)
        ):
            raise ValueError("Different release angle or peak measurement")
        metrics = rules.motion.g.measure(
            dict(key=[step, rig.name, rules.grid.SLOT, tooth, "torque", start], result=data),
            settings,
            rig.machine.follower.inertia,
        )
        out[method] = rules.adjusted(
            prep, dict(**metrics, status=data["status"], rejected=data["failures"])
        )
    return out


def explain(records):
    """Describe every resolved release, including failed starts."""
    out = {}
    for m in rules.METHODS:
        sources = [(setup[m, start][1], rows[m]) for start, setup, rows in records]
        if len(sources) != 32:
            raise ValueError("Need the complete directed panel")
        good = [(p, q) for p, q in sources if q is not None]
        if len(good) != sum(p["extra_eV"] is not None for p, q in sources):
            raise ValueError("Missing setup")
        out[m] = dict(
            attempted=len(sources),
            resolved=len(good),
            setup_rejected=sum(bool(p["rejected"]) for p, q in sources),
            max_setup={
                k: max((p[k] for p, q in good), default=None)
                for k in ("extra_eV", "peak_nN", "driver_pN_nm", "follower_pN_nm")
            },
            max_shift_pitch=max((abs(p["offset_pitch"]) for p, q in good), default=None),
            max_support_nN=max((q["result"]["peak_reaction_nn"] for p, q in good), default=None),
            peak_in_first_42ps=sum(q["peak"]["time_ps"] <= 42.0 for p, q in good),
            support_miss_in_first_42ps=sum(
                q["peak"]["time_ps"] <= 42.0 and "support" in q["result"]["failures"]
                for p, q in good
            ),
        )
    return out
