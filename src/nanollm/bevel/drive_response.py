"""Measure signed progress with a fixed command sequence and replay the crossover."""

from __future__ import annotations

import math

import numpy as np

from . import dynamics as d
from . import launch, pitch
from . import launch_checks as ck
from . import open_loop as plan


def overlap(arrays, expected, parent_torque=None):
    """Recover the original checksum even though the following command may have changed."""
    trace = arrays["trace"]
    if parent_torque is not None:
        trace = trace.copy()
        trace[-1, launch.COLUMNS.index("command_ev")] = parent_torque
    actual = ck.hash_arrays(arrays["x"], arrays["v"], arrays["f"], trace)
    if actual != expected:
        raise ValueError("Observed motion differs before the intervention")


def measure(system, trace, table):
    """Read the applied commands from the trace, independent of the motor implementation."""
    r = ck.trace_columns(trace)
    q = system.trial
    stride = system.stride
    n = plan.COUNT * stride
    if (
        len(trace) != n + 1
        or len(table) != plan.COUNT + 1
        or table[-1] != table[-2]
        or q.cold
        or r["time_ps"][-1] != 36.0
        or abs(abs(q.omega) * 36 - d.PITCH) > 1e-14
    ):
        raise ValueError("Expected one pitch period and a held final torque")
    applied = np.asarray(table, dtype=float)
    if not np.all((applied >= 0) & (applied <= system.drive.limit)):
        raise ValueError("Command outside the intervention bounds")
    ck.same(
        r["command_ev"],
        applied[np.arange(n + 1) // stride] * (q.load / d.TORQUE),
        1e-10,
        "prescribed torque",
    )
    pitch.ledger(system, r)
    angles = {key: np.unwrap(r[key + "_rad"]) for key in pitch.ENDS}
    intervals = []
    for i in range(plan.COUNT):
        a, b = i * stride, (i + 1) * stride
        window = q.omega * stride * system.dt
        speeds = {key: float((theta[b] - theta[a]) / window) for key, theta in angles.items()}
        work = {key: float(r[key][b] - r[key][a]) for key in ("input_ev", "positive_ev", "load_ev")}
        intervals.append(
            dict(
                time_ps=float(r["time_ps"][a]),
                instant=float(r["drive_rad_ps"][a] / q.omega),
                average=float((r["drive_rad"][a] - r["drive_rad"][a - stride]) / window)
                if a
                else 1.0,
                rim_instant=float(r["drive_rim_rad_ps"][a] / q.omega),
                command=float(applied[i]),
                clipped=bool(applied[i] <= 1e-10 or applied[i] >= system.drive.limit - 1e-10),
                peak_nn=float(np.max(r["mesh_nn"][a : b + 1])),
                **speeds,
                **work,
            )
        )
    return dict(
        full=pitch.reduce(intervals),
        before=pitch.reduce(intervals[: plan.SWITCH]),
        after=pitch.reduce(intervals[plan.SWITCH :]),
        intervals=intervals,
        worst_drift_teeth=float(np.abs(angles["drive"] - angles["output"]).max() / d.PITCH),
        max_balance_error_ev=float(np.max(abs(r["residual_ev"]))),
        final_balance_error_ev=float(r["residual_ev"][-1]),
        ideal_load_ev=float(q.omega * q.load * 36 / d.TORQUE),
        peak_imbalance_nn=float(np.max(r["imbalance_nn"])),
    )


def comparison(records, earlier):
    """Summaries within each direction and a two-factor comparison for the reverse history."""
    results = {}
    cells = {}
    for step in ("coarse", "refined"):
        paired = {}
        for sign in ("forward", "reverse"):
            prefix = f"p59-{step}-{sign}-"
            constant = records[prefix + "constant"]["metrics"]["full"]
            scores = {}
            for mode in ("instant", "average"):
                control = earlier[prefix + mode]["metrics"]["full"]
                scores[mode] = dict(
                    output_mae=constant["mae"]["output"] - control["mae"]["output"],
                    rim_mae=constant["mae"]["output_rim"] - control["mae"]["output_rim"],
                    travel=constant["signed_progress"]["output"]
                    - control["signed_progress"]["output"],
                    **{
                        k: constant[k] - control[k]
                        for k in ("positive_ev", "input_ev", "load_ev", "peak_nn")
                    },
                )
            paired[sign] = scores
        results[step] = dict(
            **paired,
            mean_output_mae={
                k: math.fsum(s[k]["output_mae"] for s in paired.values()) / 2
                for k in ("instant", "average")
            },
        )
        name = f"p59-{step}-reverse-"
        original = earlier[name + "instant"]["metrics"]["intervals"]
        switched = records[name + "crossed"]["metrics"]["intervals"]
        for values in (original, switched):
            if len(values) != plan.COUNT or [w["time_ps"] for w in values] != [
                0.5 * i for i in range(plan.COUNT)
            ]:
                raise ValueError("Incomplete crossover")
        if any(
            any(
                not math.isclose(u[k], v[k], rel_tol=1e-11, abs_tol=1e-11)
                for k in u
                if k != "clipped"
            )
            for u, v in zip(original[: plan.SWITCH], switched[: plan.SWITCH], strict=True)
        ):
            raise ValueError("Different observations before the crossover")
        other = "refined" if step == "coarse" else "coarse"
        cells[step, step] = pitch.reduce(original[plan.SWITCH :])
        cells[step, other] = pitch.reduce(switched[plan.SWITCH :])

    def decompose(key, sub=None):
        def outcome(i, j):
            x = cells[i, j][key]
            return x if sub is None else x[sub]

        return plan.partition(
            *(outcome(i, j) for i in ("coarse", "refined") for j in ("coarse", "refined"))
        )

    return dict(
        constant=results,
        crossover=dict(
            intervals=plan.COUNT - plan.SWITCH,
            order=["coarse", "refined"],
            output_mae=decompose("mae", "output"),
            rim_mae=decompose("mae", "output_rim"),
            speed=decompose("signed_progress", "output"),
            positive_ev=decompose("positive_ev"),
            input_ev=decompose("input_ev"),
            load_ev=decompose("load_ev"),
            peak_nn=decompose("peak_nn"),
        ),
    )
