"""Reconstruct both speed estimates and their work ledgers from signed drive traces."""

from __future__ import annotations

import math

import numpy as np

from . import dynamics as d
from .launch_checks import same, trace_columns

ENDS = ("drive", "output", "drive_rim", "output_rim")


def controls(s, r, method):
    stride = s.stride
    n = len(r["time_ps"]) - 1
    if stride <= 0 or n % stride or method not in ("average", "instant"):
        raise ValueError("Use complete motor intervals")
    boundaries = np.arange(0, n + 1, stride)
    q = s.trial
    duration = s.dt * stride
    instant = r["drive_rad_ps"][boundaries] / q.omega
    average = np.r_[1.0, np.diff(r["drive_rad"][boundaries]) / (q.omega * duration)]
    signal = instant if method == "instant" else average
    limits = np.clip(s.drive.bias + s.drive.gain * (1.0 - signal), 0, s.drive.limit)
    expected = limits[np.arange(n + 1) // stride] * q.load / d.TORQUE
    same(r["command_ev"], expected, 1.0e-10, "causal feedback")
    return boundaries, instant, average, limits


def ledger(s, r):
    """Check every kick and drift on both shafts independently of the writer."""
    h = s.dt
    ti, to = s.inertia
    time = r["time_ps"]
    energy = r["potential_ev"] + r["kinetic_ev"]
    same(time, h * np.arange(len(time)), 1.0e-11, "time")
    same(r["bath_ev"], 0.0, 0.0, "disabled bath")
    if np.min(r["kinetic_ev"]) < 0 or np.min(r["mesh_nn"]) < 0:
        raise ValueError("Negative motion magnitude")
    command = r["command_ev"][:-1]
    first = r["drive_torque_ev"]
    mid = r["drive_rad_ps"][:-1] + 0.5 * h * (first[:-1] + command) / ti
    same(np.diff(r["drive_rad"]), h * mid, 1.0e-12, "input angle")
    same(
        r["drive_rad_ps"][1:], mid + 0.5 * h * (first[1:] + command) / ti, 1.0e-11, "input impulse"
    )
    dwork = np.diff(r["drive_rad"]) * command
    same(r["input_ev"], np.r_[0.0, np.cumsum(dwork)], 1.0e-9, "drive work")
    same(r["positive_ev"], np.r_[0.0, np.cumsum(np.maximum(0.0, dwork))], 1.0e-9, "positive input")
    drag = abs(s.trial.load / s.trial.omega) / d.TORQUE
    second = r["output_torque_ev"]
    u = r["output_rad_ps"][:-1] + 0.5 * h * second[:-1] / to
    v = u * math.exp(-h * drag / to)
    same(r["output_rad_ps"][1:], v + 0.5 * h * second[1:] / to, 1.0e-11, "output impulse")
    same(np.diff(r["output_rad"]), h * 0.5 * (u + v), 1.0e-12, "output angle")
    same(
        r["load_ev"],
        np.r_[0.0, np.cumsum(0.5 * to * (u - v) * (u + v))],
        1.0e-9,
        "dissipated energy",
    )
    if np.min(np.diff(r["load_ev"])) < 0:
        raise ValueError("Negative delivered energy")
    same(
        r["residual_ev"],
        r["input_ev"] - r["load_ev"] - (energy - energy[0]),
        1.0e-9,
        "energy ledger",
    )


def reduce(rows):
    def mean(series):
        return math.fsum(series) / len(rows)

    return dict(
        readings=len(rows),
        mae={k: mean(abs(r[k] - 1.0) for r in rows) for k in ENDS},
        signed_progress={k: mean(r[k] for r in rows) for k in ENDS},
        drive_end_rim_gap=mean(abs(r["drive"] - r["drive_rim"]) for r in rows),
        instant_end_rim_gap=mean(abs(r["instant"] - r["rim_instant"]) for r in rows),
        clipped=sum(r["clipped"] for r in rows),
        peak_nn=max(r["peak_nn"] for r in rows),
        positive_ev=math.fsum(r["positive_ev"] for r in rows),
        input_ev=math.fsum(r["input_ev"] for r in rows),
        load_ev=math.fsum(r["load_ev"] for r in rows),
    )


def analyze(s, trace, method):
    r = trace_columns(trace)
    q = s.trial
    idx, instant, average, levels = controls(s, r, method)
    ledger(s, r)
    if (
        len(idx) != 73
        or q.cold
        or r["time_ps"][-1] != 36.0
        or abs(abs(q.omega) * 36 - d.PITCH) > 1.0e-14
    ):
        raise ValueError("Expected 72 complete commands in one pitch interval")
    angles = {k: np.unwrap(r[k + "_rad"]) for k in ENDS}
    out = []
    for i, (a, b) in enumerate(zip(idx[:-1], idx[1:], strict=True)):
        denom = q.omega * (b - a) * s.dt
        speeds = {k: float((v[b] - v[a]) / denom) for k, v in angles.items()}
        work = {k: float(r[k][b] - r[k][a]) for k in ("input_ev", "positive_ev", "load_ev")}
        out.append(
            dict(
                time_ps=float(r["time_ps"][a]),
                instant=float(instant[i]),
                average=float(average[i]),
                rim_instant=float(r["drive_rim_rad_ps"][a] / q.omega),
                command=float(levels[i]),
                clipped=bool(levels[i] <= 1.0e-10 or levels[i] >= s.drive.limit - 1.0e-10),
                peak_nn=float(r["mesh_nn"][a : b + 1].max()),
                **speeds,
                **work,
            )
        )
    return dict(
        full=reduce(out),
        opening=reduce(out[:18]),
        continuation=reduce(out[18:]),
        intervals=out,
        worst_drift_teeth=float(np.max(abs(angles["drive"] - angles["output"])) / d.PITCH),
        max_balance_error_ev=float(np.abs(r["residual_ev"]).max()),
        final_balance_error_ev=float(r["residual_ev"][-1]),
        ideal_load_ev=float(q.omega * q.load * 36 / d.TORQUE),
        peak_imbalance_nn=float(r["imbalance_nn"].max()),
    )


def compare(by_name):
    def at(step, signed):
        prefix = "p59-" + step + "-" + ("forward" if signed > 0 else "reverse") + "-"
        a, b = (by_name[prefix + method] for method in ("average", "instant"))

        def diff(segment):
            x, y = a[segment], b[segment]
            return dict(
                output_mae=x["mae"]["output"] - y["mae"]["output"],
                output_rim_mae=x["mae"]["output_rim"] - y["mae"]["output_rim"],
                clipped=x["clipped"] - y["clipped"],
                work_ev=x["load_ev"] - y["load_ev"],
                supplied_ev=x["positive_ev"] - y["positive_ev"],
                peak_nn=x["peak_nn"] - y["peak_nn"],
            )

        return {k: diff(k) for k in ("full", "opening", "continuation")}

    if len(by_name) != 8:
        raise ValueError("Incomplete time steps or methods")
    summary = {}
    for step in ("refined", "coarse"):
        a, b = at(step, 1), at(step, -1)
        summary[step] = dict(
            forward=a,
            reverse=b,
            output_mae=0.5 * (a["full"]["output_mae"] + b["full"]["output_mae"]),
        )
    return summary
