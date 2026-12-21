"""Independent checks on steady-torque dynamics and ratings for the original six goals."""

from __future__ import annotations

import math
from dataclasses import asdict

from atompile import coupled as accounting
from atompile.torque import close
from nanollm.gears import dynamics
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.synthesis import space
from nanollm.transmission import radial

from . import physical, powered


def clip(x):
    return max(0.0, min(1.0, x))


def grade(result, req):
    """Only support is allowed to change a failure decision on the same trajectory."""
    state = result["status"]
    out = dict(
        status=state,
        admissible=False,
        accurate=False,
        delivery_fraction=None,
        utility=-1.0,
        credit=0.0,
    )
    if state == "unseated":
        return out
    remaining = set(result["failures"]) - {"support"}
    peak = result["peak_reaction_nn"]
    support = clip(1.0 - peak / req.support)
    delivery = result["delivery_fraction"]
    accurate = not remaining
    passed = accurate and peak <= req.support
    credit = min(1.0, result["work_vs_ideal"]) if passed else 0.0
    if passed:
        target = dict(
            delivery=clip(delivery),
            tracking=clip(1.0 - result["peak_phase_teeth"] / 0.30),
            reaction=support,
        )
        utility = 0.5 + 0.25 * (credit + target[req.goal])
    else:
        t = result["steps"] / result["requested_steps"]
        late = result["late_throughput"]
        speed = 0.0 if late is None else clip(1.0 - abs(1.0 - late))
        utility = -1.0 + 0.25 * (t + speed + support)
    return dict(
        out,
        admissible=passed,
        accurate=accurate,
        delivery_fraction=delivery,
        credit=credit,
        utility=utility,
    )


def diagnostics(raw, spec, request, move, case, plan):
    """Recompute the full imposed configuration independently of the integrator."""
    q = request
    duty = asdict(powered.motor(q, case, spec["dt"]))
    duty["loads"] = list(duty["loads"])
    a, b = (int(s[1:]) for s in q.window.pair.split("-"))
    load = duty["loads"][0]
    pitch = duty["pitch_ps"]
    duration = spec["pitches"] * pitch
    steps = 2 * math.ceil(0.5 * duration / spec["dt"])
    cold = case.get("cold", False)
    if (
        raw["version"] != "torque-and-support-v1"
        or raw["request"] != duty
        or raw["gain"] != 1
        or raw["ratio"] != a / b
        or raw["clock"] != (move[4] - duty["start"]) % b
        or raw["cold"] != cold
        or raw["pitches"] != spec["pitches"]
        or raw["requested_steps"] != steps
        or not 0 <= raw["steps"] <= steps
        or raw["stiffness_n_m"] != plan["stiffness_n_m"]
        or raw["damping_ratio"] != plan["damping_ratio"]
        or raw["stroke_angstrom"] != radial.STROKE
    ):
        raise ValueError("Wrong torque, timing or mounting")
    close(
        raw["span_angstrom"], round(q.window.span + space.SPACING[move[2]], 6) + duty["span_delta"]
    )
    close(raw["axial_angstrom"], q.window.axial + space.AXIAL[move[3]] + duty["axial_delta"])
    close(raw["dt_ps"], duration / steps)
    close(raw["torque_pn_nm"], load * a / b)
    close(raw["ideal_work_ev"], abs(load) * math.tau * spec["pitches"] / (b * EV_TO_PN_NM))
    close(raw["target_driver_rad_ps"], math.copysign(math.tau / (a * pitch), load))
    close(raw["drag_ev_ps"], abs(load) * b * pitch / (math.tau * EV_TO_PN_NM))
    spring = plan["stiffness_n_m"] / radial.TO_NEWTON_PER_METER
    close(raw["spring_ev_a2"], spring)
    if (
        min(raw[k] for k in ("driver_inertia_ev_ps2", "follower_inertia_ev_ps2", "mass_ev_ps2_a2"))
        <= 0
    ):
        raise ValueError("Missing mass or inertia")
    close(
        raw["damping_ev_ps_a2"],
        2 * plan["damping_ratio"] * math.sqrt(raw["mass_ev_ps2_a2"] * spring),
    )
    row = dict(
        condition="rest" if cold else "warm",
        pitch_ps=pitch,
        load_pn_nm=load,
        support_nn=q.support,
        clamped=False,
        applied_torque_pn_nm=raw["torque_pn_nm"],
        **{
            k: raw[k]
            for k in (
                *accounting.CONFIG,
                "pitches",
                "dt_ps",
                "ideal_work_ev",
                "status",
                "steps",
                "admissible",
                "credit",
                "failures",
            )
        },
        **{k: raw.get(k) for k in (*accounting.RESULTS, "reason")},
    )
    accounting.verify(row, teeth=(a, b))
    return row


def check_masses(raw, sizes, window, move):
    for i, (part, shaft) in enumerate(
        zip(window.pair.split("-"), ("driver", "follower"), strict=True)
    ):
        inertia, mass = sizes[part, move[i]]
        close(raw[shaft + "_inertia_ev_ps2"], inertia * dynamics.INERTIA_CONVERSION)
        if i == 1:
            close(raw["mass_ev_ps2_a2"], mass * dynamics.INERTIA_CONVERSION)


def checked(block, plan, sizes=None):
    q = space.Request.read(block["request"])
    for move, trials in zip(block["programs"], block["trials"], strict=True):
        for case, raw in zip(block["conditions"], trials, strict=True):
            diagnostics(raw, block, q, move, case, plan)
            if sizes is not None:
                check_masses(raw, sizes, q.window, move)
    return q


def ratings(block, req):
    if req.window != space.Request.read(block["request"]).window:
        raise ValueError("Rerating may change only the support limit and the goal")
    return [[grade(r, req) for r in group] for group in block["trials"]]


def targets(block, role, prior):
    req = space.Request.read(block["request"])
    for q in physical.variants(req, role, prior):
        scores = ratings(block, q)
        yield q, [space.robustness(outcomes) for outcomes in scores]


def validation(block):
    """Keep exactly the fields consumed by the shared library validation routine."""
    return dict(
        index=block["index"],
        request=block["request"],
        conditions=block["conditions"],
        programs=block["programs"],
        physical=ratings(block, space.Request.read(block["request"])),
    )


def dimensions(assembly=physical.ASSEMBLY):
    import pyarrow.parquet as pq

    path = assembly / "assembly_parts-reference.parquet"
    cols = ["part", "edit", "inertia_amu_a2", "mass_da"]
    rows = pq.ParquetFile(path).read(columns=cols).to_pylist()
    parts = {(v["part"], v["edit"]): (v["inertia_amu_a2"], v["mass_da"]) for v in rows}
    if len(parts) != 88 or len(rows) != 88:
        raise ValueError("Incomplete standalone assembly library")
    return parts
