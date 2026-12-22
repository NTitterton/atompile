"""Short-interval diagnostics for end-driven flexible and rigid gears."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import dynamics as d
from . import motor, shafts
from .launch import count
from .launch_checks import same, trace_columns


def temperature(system, v):
    free = ~system.fixed
    twice_k = system.mass[free] @ (v[free] ** 2).sum(1)
    return float(twice_k / (3 * int(free.sum()) * (1.380649e-23 / 1.602176634e-19)))


def duration_stats(dt, force):
    width = count(0.1, dt)
    if len(force) < width + 1:
        raise ValueError("Need at least 0.1 ps of force samples")
    # Trapezoidal average of the magnitude in a moving window.
    q = np.r_[0.0, np.cumsum((force[1:] + force[:-1]) * 0.5)]
    return dict(
        mesh_peak_nn=float(force.max()),
        mesh_peak_ps=float(dt * np.argmax(force)),
        mesh_mean_peak_nn=float(((q[width:] - q[:-width]) / width).max()),
    )


def metrics(q, cmd, dt, columns):
    r = columns
    n = len(r["time_ps"]) - 1
    stride = count(cmd.interval_ps, dt)
    w = q.omega
    if n % stride != 0 or q.cold:
        raise ValueError("Use full warm control periods")
    sample = np.arange(0, n, stride)
    t = r["time_ps"]
    same(t, dt * np.arange(n + 1), 1e-11, "clock")
    end = r["drive_rad_ps"][sample] / w
    rim = r["drive_rim_rad_ps"][sample] / w
    applied = r["command_ev"][sample] / (q.load / d.TORQUE)
    same(applied, np.clip(cmd.bias + cmd.gain * (1 - end), 0, cmd.limit), 1e-11, "motor")
    would = np.clip(cmd.bias + cmd.gain * (1 - rim), 0, cmd.limit)
    delta = np.abs(end - rim)
    samples = [
        dict(
            time_ps=float(t[i]),
            drive_rate_fraction=float(a),
            rim_rate_fraction=float(b),
            command=float(c),
            rim_command=float(u),
            output_progress_ps=float(r["output_rad"][i] / w),
            load_ev=float(r["load_ev"][i]),
        )
        for i, a, b, c, u in zip(sample, end, rim, applied, would, strict=True)
    ]
    travel = w * t[-1]
    twist = {}
    for role in ("drive", "output"):
        diff = (r[role + "_rim_rad"] - r[role + "_rad"]) / d.PITCH
        twist[role + "_twist_max_teeth"] = float(np.abs(diff).max())
        twist[role + "_twist_end_teeth"] = float(diff[-1])
    ledger = {name: float(r[name][-1]) for name in ("input_ev", "load_ev", "positive_ev")}
    work_target = q.load * travel / d.TORQUE
    summary = dict(
        **duration_stats(dt, r["mesh_nn"]),
        **twist,
        **ledger,
        speed_gap=float(delta.mean()),
        speed_gap_max=float(delta.max()),
        command_gap=float(np.abs(applied - would).mean()),
        full_changes=int((np.abs(applied - would) >= cmd.limit - 1e-9).sum()),
        clipped_low=int((applied <= 1e-10).sum()),
        clipped_high=int((applied >= cmd.limit - 1e-10).sum()),
        reading_count=len(samples),
        drive_progress=float(r["drive_rad"][-1] / travel),
        output_progress=float(r["output_rad"][-1] / travel),
        drive_rim_progress=float(r["drive_rim_rad"][-1] / travel),
        output_rim_progress=float(r["output_rim_rad"][-1] / travel),
        ideal_load_ev=float(work_target),
        load_vs_ideal=float(r["load_ev"][-1] / work_target),
        energy_change_ev=float(
            r["potential_ev"][-1] - r["potential_ev"][0] + r["kinetic_ev"][-1] - r["kinetic_ev"][0]
        ),
        absolute_residual_ev=float(abs(r["residual_ev"]).max()),
        last_residual_ev=float(r["residual_ev"][-1]),
    )
    return summary, samples


def flexible(system, trace):
    return metrics(system.trial, system.drive, system.dt, trace_columns(trace))


def rigid(config, design, q, cmd):
    """Run a full pitch and keep the same warm prefix and applied commands."""
    q = replace(q, pitches=1, dt=config["duty"]["rigid_step_fs"] / 1000)
    t = motor.solve(design, q, shafts.load(), cmd).trace
    n = count(config["duty"]["duration_ps"], q.dt)
    if len(t) <= n + 1:
        raise ValueError("Missing rigid comparison")
    t = t[: n + 1]
    u = t[:, 24]
    omega = t[:, 3]
    drive = t[:, 1] - t[0, 1]
    output = t[:, 2] - t[0, 2]
    torque = t[:, 25]
    gear = d.assembly()
    load = t[:, 4]
    pe = t[:, 5]
    ke = 0.5 * (gear.drive.inertia * u**2 + gear.output.inertia * omega**2)
    power = torque[:-1] * np.diff(drive)
    net = np.r_[0.0, np.cumsum(power)]
    positive = np.r_[0.0, np.cumsum(np.maximum(power, 0))]
    error = net - load - (pe - pe[0] + ke - ke[0])
    return metrics(
        q,
        cmd,
        q.dt,
        dict(
            time_ps=t[:, 0],
            drive_rad=drive,
            output_rad=output,
            drive_rim_rad=drive,
            output_rim_rad=output,
            drive_rad_ps=u,
            drive_rim_rad_ps=u,
            command_ev=torque,
            input_ev=net,
            positive_ev=positive,
            load_ev=load,
            kinetic_ev=ke,
            potential_ev=pe,
            residual_ev=error,
            mesh_nn=np.linalg.norm(t[:, 9:12], axis=1) * d.NN,
        ),
    )
