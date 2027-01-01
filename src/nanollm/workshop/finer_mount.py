"""Replay the feedback controller on exactly the same atoms at half the shorter step."""

from __future__ import annotations

import json
import math

import numpy as np

from atompile import split_tolerance as mount

from . import shaft_archive as archive

solver = archive.solver
history = solver.history
gov, fb = history.gov, history.fb
parts = archive.parts


def geometry(shapes, start):
    def rotor(n, teeth):
        p = shapes[n]
        return parts.Rotor(n, teeth, parts.Atoms(p.z, p.x), p.bonds, archive.NAME)

    name = start["drawing"]
    key = name, start["arm"], start["position"], start["step"], start["direction"]
    if start["arm"] not in mount.mount.FEEDBACK or name not in mount.mount.WHEELS:
        raise ValueError("Choose an original feedback launch")
    source = json.loads(start["settings_json"])
    a, b = rotor("S8", 8), rotor(name, 16)
    if start != mount.setting(start["id"], key, source, b.inertia, a.inertia):
        raise ValueError("Changed mounting inputs")
    if start["driver_rad"]:
        a = archive.beam.reorient(a, start["driver_rad"])
    for item, label in ((a, "driver"), (b, "follower")):
        archive.d.control.close(
            item.inertia * archive.dynamics.INERTIA_CONVERSION, source[label + "_inertia_ev_ps2"]
        )
    return parts.Mesh(a, b), source


def motion(mesh, source):
    """Compute 42 two-ps commands, then repeat them as an open-loop check from rest."""
    dt, n = source["dt_ps"], source["requested_steps"]
    every = round(fb.INTERVAL / dt)
    width = history.api.sparse.width("every2")
    if (
        dt not in (0.005, 0.00125, 0.000625)
        or type(n) is not int
        or dt * n != 672
        or every * dt != fb.INTERVAL
        or every * width * dt != 2
        or fb.SAMPLES * every * dt != 84
    ):
        raise ValueError("Changed controller times")
    params = history.fast.earlier.parameters(mesh, source)
    params[20:] = [fb.CAP, fb.CAP * fb.SPEED, fb.CAP * fb.RELATIVE]
    prefix = gov.integrate(mesh, params, fb.SAMPLES * every, width * every)
    controls = prefix[: -1 : width * every, -1]
    total = n * 3
    tape = np.full(total // every, fb.CAP)
    tape[: len(controls) * width] = np.repeat(controls, width)
    state = gov.integrate(mesh, params, total, every, tape)
    history.slow.equal_prefix(prefix, state)
    if (
        state[-1, -1]
        or np.any(state[:, 14:17])
        or np.any(state[fb.SAMPLES * every : -1, -1] != fb.CAP)
    ):
        raise ValueError("Shifted shaft or changed command after startup")
    return state, tape


def startup(trace, tape, source, ordinary):
    """Recompute motor work from the actual commands and travel in each direction."""
    cfg = dict(
        source,
        gain=fb.CAP,
        stroke_angstrom=1.0,
        spring_ev_a2=0.0,
        damping_ev_ps_a2=0.0,
        mass_ev_ps2_a2=1.0,
        controller=dict(
            interval_ps=fb.INTERVAL, speed=fb.CAP * fb.SPEED, relative=fb.CAP * fb.RELATIVE
        ),
        bias_torque_pn_nm=source["torque_pn_nm"],
        profile_sha256=gov.signature(tape),
    )
    measured = gov.metrics(trace, cfg, tape)
    changed = {
        "positive_work_ev",
        "net_work_ev",
        "energy_error_ev",
        "energy_error_fraction",
        "delivery_fraction",
        "admissible",
        "failures",
        "credit",
    }
    for k, v in ordinary.items():
        if k not in changed:
            if type(v) is float:
                fb.close(v, measured[k])
            elif v != measured[k]:
                raise ValueError("Changed mechanical readings")
    result = ordinary | {k: measured[k] for k in changed}
    n = result["steps"]
    rate = source["target_driver_rad_ps"]
    delta = math.copysign(1, rate) * np.diff(trace[:, 1])
    stride = round(fb.INTERVAL / source["dt_ps"])
    cutoff = fb.SAMPLES * stride
    boundaries = [(i, min(n, i + stride)) for i in range(0, min(n, cutoff), stride)]
    if n > cutoff:
        boundaries.append((cutoff, n))
    travel = [
        [
            float(trace[i, 3] / rate),
            float(trace[i, 4] / (-rate * 0.5)),
            float(trace[i, -1]),
            float(np.maximum(0, delta[i:j]).sum()),
            float(np.maximum(0, -delta[i:j]).sum()),
        ]
        for i, j in boundaries
    ]
    return dict(
        result=result,
        travel=travel,
        impulse_pN_nm_ps=fb.MOTOR * source["dt_ps"] * float((trace[:-1, -1] / fb.CAP).sum()),
        trace=gov.signature(trace),
        peak=history.fast.seat.signature(
            trace, dict(**result, initial_phase_teeth=source["initial_phase_teeth"])
        ),
        end=dict(
            driver_rad_ps=float(trace[-1, 3]),
            follower_rad_ps=float(trace[-1, 4]),
            contact_eV=float(trace[-1, 6]),
            mid_follower_turns=float((trace[n // 2, 2] - trace[0, 2]) / math.tau),
        ),
    )


def pack(state, tape, source):
    if len(state) == 1:
        return dict(
            initial=state[0, :14].tolist(), intervals=[], trace=gov.signature(state[0, :14])
        )
    full = history.drive.record(state[:, :14], source)
    n = source["requested_steps"]
    stride = round(fb.INTERVAL / source["dt_ps"])
    first = state[: n + 1].copy()
    first[-1, -1] = 0.0
    head = startup(first, tape[: n // stride], source, full["intervals"][0]["result"])
    return dict(
        initial=full["initial"],
        startup=head,
        boundary=full["intervals"][0]["end"],
        later=full["intervals"][1:],
        trace=full["trace"],
        commands=gov.signature(state[:-1:stride, -1]),
    )


def simulate(shapes, start, *, reference=False):
    """Keep all settings fixed except the time increment and required step count."""
    mesh, source = geometry(shapes, start)
    if not reference:
        if start["step"] != "1.25fs":
            raise ValueError("Halve the shorter step only")
        source = dict(
            source, dt_ps=source["dt_ps"] / 2, requested_steps=source["requested_steps"] * 2
        )
    release = solver.equilibrium(mesh, source)
    initial = solver.inspect(release)[0]
    if initial is None:
        return release, None
    src = dict(source, initial_phase_teeth=initial)
    state, tape = motion(mesh, src)
    return release, pack(state, tape, src)
