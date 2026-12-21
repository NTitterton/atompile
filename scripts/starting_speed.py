"""Factor the sign of a command, engagement and initial velocities on a fixed 4:1 drive."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import feedback as fb
import feedback_results as energy
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.transmission import governor as gv

base = fb.base
PLAN = Path("configs/starting-speed.json")
RUNS = Path("runs/starting-speed")
WINNER = Path("reports/reducer-feedback.json")


def settings():
    s, ref = base.read(PLAN), base.read(WINNER)
    prev = fb.settings()
    if (
        s["version"] != "starting-speed-v1"
        or s["snapshot"] != prev["snapshot"]
        or s["layout"] != ref["layout"][:5]
        or s["gain"] != ref["layout"][5]
        or s["feedback"] != [1, 25, 0]
        or s["loads"] != prev["commands"][::2]
        or s["wheel"] != "S32"
        or s["program"] != 15
        or s["steps_ps"] != [0.01, 0.005]
        or s["contacts"] != ["free", "loaded"]
        or s["starts"] != ["at-rest", "moving"]
        or (s["pitches"], s["pitch_ps"], s["n"]) != (32, 150, 9)
    ):
        raise ValueError("Wrong launch study")
    return s


def tasks(s):
    cases = base.frames(base.setup(), "development")
    order = []
    for dt, i, load, seat in product(s["steps_ps"], range(s["n"]), s["loads"], s["contacts"]):
        trial = replace(cases[i], setup=0 if load > 0 else 7)
        task = base.job((*s["layout"], s["gain"]), i, trial, dt, s["pitches"])
        point = task[2].request()
        if (
            point.loads != (load,)
            or point.pitch_ps != s["pitch_ps"]
            or trial.wheel != s["wheel"]
            or trial.design.program != s["program"]
        ):
            raise ValueError("Changed assembly")
        order.append((seat, task))
    return order


def contract(job):
    seat, task = job
    return dict(**base.drive.schedule_record(task), seating=seat)


def switch_speed(mesh, m):
    """Retain engagement, spring and command. Only change the two initial velocities."""
    if m["profile_sha256"] is not None or type(m["cold"]) is not bool:
        raise ValueError("Expected fixed feedback with no recorded command sequence")
    cold = not m["cold"]
    config = dict(m, cold=cold)
    if m["status"] == "unseated":
        return config, None
    a, b = mesh.driver, mesh.follower
    ctrl = gv.Governor(**m["controller"])
    rate = m["target_driver_rad_ps"]
    ideal = -rate * mesh.ratio
    dt = m["dt_ps"]
    steps = m["requested_steps"]
    ib = m["follower_inertia_ev_ps2"]
    mass = m["mass_ev_ps2_a2"]
    params = (
        m["span_angstrom"],
        m["axial_angstrom"],
        m["request"]["scale"],
        a.period,
        b.period,
        math.pi + b.period * (m["clock"] + 0.5),
        m["initial_phase_teeth"],
        dt,
        m["driver_inertia_ev_ps2"],
        ib,
        math.exp(-dt * m["drag_ev_ps"] / ib),
        m["bias_torque_pn_nm"] / gv.EV_TO_PN_NM,
        0 if cold else rate,
        0 if cold else ideal,
        mass,
        m["spring_ev_a2"],
        math.exp(-dt * m["damping_ev_ps_a2"] / mass),
        m["stroke_angstrom"],
        rate,
        ideal,
        m["gain"],
        ctrl.speed,
        ctrl.relative,
    )
    tr = gv.integrate(mesh, params, steps, ctrl.stride(dt, steps))
    result = gv.metrics(tr, config)
    if not result.keys() <= config.keys():
        raise ValueError("Inconsistent trajectory fields")
    config.update(result)
    return config, tr


def initial(whole, m, trace):
    if trace is None:
        return {}
    start = trace[0]
    rate = 0 if m["cold"] else m["target_driver_rad_ps"]
    if (
        start[3] != rate
        or start[4] != -rate * whole.ratio
        or (start[[0, 1, 14, 15]] != 0).any()
        or start[2]
        != math.pi
        + whole.follower.period * (m["clock"] + 0.5)
        + whole.follower.period * m["initial_phase_teeth"]
    ):
        raise ValueError("Incorrect velocities or phase")
    contact = whole.contacts(
        [start[1], start[2], m["span_angstrom"], m["axial_angstrom"]], scale=m["request"]["scale"]
    )
    return dict(
        contact_error=float(np.max(np.abs(contact[[0, 1, 2, 3, 4, 5, 7]] - start[6:13]))),
        initial_contact_ev=float(start[6]),
        initial_torque_ev=float(start[11]),
        initial_motor_gain=float(start[-1]),
    )


def measure(bench, job, control):
    seat, ((k, z, g), _, t) = job
    mesh, full, gap, mount, request = bench.machine(t)
    m, tr = gv.run(
        mesh,
        mount,
        request,
        gv.Governor(*control),
        stiffness=k,
        zeta=z,
        gain=g,
        cold=seat == "free",
        pitches=t.pitches,
        record=True,
    )
    first = dict(run=m, **initial(full, m, tr))
    del tr
    r, tr = switch_speed(mesh, m)
    second = dict(run=r, **initial(full, r, tr))
    rows = [first, second] if m["cold"] else [second, first]
    return dict(
        **contract(job),
        axial_gap=gap,
        atoms=len(full.driver.atoms) + len(full.follower.atoms),
        starts=rows,
    )


def check(job, row, control):
    seat, ((k, z, g), _, t) = job
    point = t.request()
    contract_fields = contract(job)
    spec = asdict(replace(point, start=0))
    spec["loads"] = list(spec["loads"])
    if (
        {f: row[f] for f in contract_fields} != contract_fields
        or row["atoms"] != 198230
        or not row["axial_gap"] > 3 * 3.4 * 1.05
        or len(row["starts"]) != 2
    ):
        raise ValueError("Wrong startup conditions")
    for cold, entry in zip((True, False), row["starts"], strict=True):
        m = entry["run"]
        energy.verify_work(m)
        ctrl = gv.Governor(*control)
        if (
            m["cold"] is not cold
            or m["controller"] != asdict(ctrl)
            or m["profile_sha256"] is not None
            or m["request"] != spec
            or m["bias_torque_pn_nm"] != spec["loads"][0] * g / 4
            or (m["stiffness_n_m"], m["damping_ratio"], m["gain"]) != (k, z, g)
            or m["dt_ps"] != t.dt
            or m["pitches"] != t.pitches
            or m["ratio"] != 0.25
            or m["clock"] != (-t.start) % 32
            or m["span_angstrom"] != t.design.span + t.dx
            or m["axial_angstrom"] != t.design.axial + t.dz
            or m["target_driver_rad_ps"]
            != math.copysign(math.pi / 4 / point.pitch_ps, point.loads[0])
        ):
            raise ValueError("Changed request")
        if m["status"] == "unseated":
            if set(entry) != {"run"}:
                raise ValueError("Unseated drive with initial energy")
            continue
        load = point.loads[0] / gv.EV_TO_PN_NM if seat == "loaded" else 0.0
        if (
            not 0 <= entry["contact_error"] < 1e-5
            or not abs(entry["initial_torque_ev"] + load) < 1e-3
            or entry["initial_motor_gain"] != ctrl.read(int(not cold), int(not cold), g)
            or m["readings"] != math.ceil(m["steps"] / ctrl.stride(t.dt, m["requested_steps"]))
            or not 0 <= m["minimum_gain"] <= m["maximum_gain"] <= gv.CAP
        ):
            raise ValueError("Seating or controller mismatch")
    a, b = row["starts"]
    if any(a.get(k) != b.get(k) for k in ("initial_contact_ev", "initial_torque_ev")) or any(
        a["run"].get(k) != b["run"].get(k)
        for k in (
            "initial_phase_teeth",
            "mass_ev_ps2_a2",
            "driver_inertia_ev_ps2",
            "follower_inertia_ev_ps2",
            "reason",
        )
    ):
        raise ValueError("Shaft speed changed initial contact")


def protocol(s):
    ctx = base.drive.context(s)
    files = [Path(__file__), Path(fb.__file__), Path(energy.__file__), gv.LIBRARY]
    return dict(
        plan=digest(PLAN),
        reference=digest(WINNER),
        **ctx,
        controller={**fb.sources(), **{p.name: digest(p) for p in files}},
        order=fingerprint([contract(t) for t in tasks(s)]),
    )


def run(root, workers, verify):
    cfg = settings()
    jobs = tasks(cfg)
    plan = protocol(cfg)
    here = root / fingerprint(plan)
    print(here, len(jobs) * 2, "trials", flush=True)
    target = here / "plan.json"
    if target.is_file() or verify:
        if plan != base.read(target):
            raise ValueError("Protocol mismatch")
    else:
        atomic_json(target, plan)
    bench = None if verify else base.drive.fw.Bench(fb.SNAPSHOT, cfg["snapshot"])

    def one(job):
        dest = here / (fingerprint(contract(job)) + ".json")
        if verify or dest.exists():
            packet = base.read(dest)
            if packet["sha256"] != fingerprint(packet["row"]) or packet["context"] != here.name:
                raise ValueError("Run changed")
            row = packet["row"]
        else:
            row = measure(bench, job, cfg["feedback"])
            check(job, row, cfg["feedback"])
            atomic_json(dest, dict(context=here.name, sha256=fingerprint(row), row=row))
        check(job, row, cfg["feedback"])
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(one, jobs), 1):
            print(n * 2, "of", len(jobs) * 2, "checked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--out", type=Path, default=RUNS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.out, args.workers, args.verify)
