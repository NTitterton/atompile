"""Export a self-contained 3D replay of complete or interrupted right-angle launches."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np

from atompile import resources
from atompile.fetch import digest
from nanollm.mechanics import EV_TO_PN_NM

from . import geometry, shafts, study

TEMPLATE = Path(__file__).with_name("view.html")


def encode(a, kind):
    return base64.b64encode(np.ascontiguousarray(a, dtype=kind).tobytes()).decode("ascii")


def bodies():
    s = geometry.assembly()
    pieces = []
    # Relative coordinates are in thousandths of Å, stored as signed 32-bit integers.
    for k in range(4):
        p = s.drive if k in (1, 2) else s.output
        m = s.chunks == k
        p0 = (s.xyz[m] - p.center) * 1000
        if np.max(abs(p0)) > 100000:
            raise ValueError("Unexpected atom units")
        pieces.append(
            dict(
                center=p.center.tolist(),
                axis=p.axis.tolist(),
                count=int(m.sum()),
                coordinates=encode(np.round(p0), "<i4"),
                atoms=encode(s.numbers[m], "u1"),
            )
        )
    return pieces


def sample(file, r, *, include=()):
    """Preserve exact extrema, requested steps and evenly spaced source frames."""
    with np.load(file, allow_pickle=False) as raw:
        t = raw["time_ps"]
        alpha, beta = raw["input_rad"], raw["output_rad"]
        force = np.linalg.norm(raw["mesh_nn"], axis=1)
        ta = raw["input_interaction_torque_ev"]
        applied = raw["motor_torque_ev"] if "motor" in r else None
        work = raw["load_work_ev"]
        clearance = raw["mesh_r_over_sigma"]
        phase = (beta - alpha) / geometry.PITCH
        guide = np.maximum(
            *(np.linalg.norm(raw["guide_" + side + "_nn"], axis=1) for side in ("a", "b"))
        )
    if not all(
        v.shape == (r["steps"] + 1,) and np.isfinite(v).all()
        for v in (t, alpha, beta, force, ta, work, clearance, phase, guide)
    ):
        raise ValueError("Different trajectory dimensions")
    trial = r["trial"]
    rotor = geometry.assembly().drive
    # Use adjacent time intervals for the acceleration change at the end of a ramp.
    if trial["cold"] and applied is None:
        ramp = trial["pitch_ps"]
        speed = np.copysign(geometry.PITCH / ramp, trial["load"]) * np.minimum(1, t / ramp)
        dk = 0.5 * rotor.inertia * np.diff(speed * speed)
        intervals = dk / np.diff(alpha)
    else:
        intervals = np.zeros(len(t) - 1)
    torque = -ta.copy()
    if len(intervals):
        before = np.r_[0.0, intervals] - ta
        after = np.r_[intervals, intervals[-1]] - ta
        torque = np.where(abs(before) > abs(after), before, after)
    action_frames = np.empty(0, dtype=int)
    info = {}
    if applied is not None:
        if applied.shape != t.shape or not np.isfinite(applied).all() or applied[-1] != 0:
            raise ValueError("Invalid applied commands")
        torque = applied.copy()
        if len(torque) > 1:
            torque[-1] = torque[-2]
        actions = np.flatnonzero(np.diff(torque) != 0) + 1
        info = dict(
            motor=r["motor"],
            stepwise=len(actions) <= 900,
            interval=r["dt_ps"] * r["stride"],
            output_fraction=r["output_fraction"],
            input_fraction=r["input_fraction"],
        )
        if info["stepwise"]:
            action_frames = actions
    torque *= EV_TO_PN_NM
    checks = (
        (t[-1], r["elapsed_ps"]),
        (work[-1], r["load_ev"]),
        (clearance.min(), r["r_over_sigma"]),
        (force.max(), r["peak_nn"]["mesh"]),
        (abs(torque).max(), r["peak_input_pn_nm"]),
        (guide.max(), max(r["peak_nn"][k] for k in ("guide_a", "guide_b"))),
    )
    if any(not np.isclose(u, v, atol=1e-9, rtol=1e-11) for u, v in checks):
        raise ValueError("Different trajectory or extrema")
    key = np.array(
        [
            force.argmax(),
            abs(torque).argmax(),
            clearance.argmin(),
            guide.argmax(),
            abs(phase).argmax(),
        ]
    )
    step = max(1, int(np.ceil(len(t) / (1600 - len(action_frames)))))
    extra = np.asarray(tuple(include), dtype=np.intp)
    if extra.ndim != 1 or ((extra < 0) | (extra >= len(t))).any():
        raise ValueError("Frame outside launch")
    ids = np.unique(np.r_[np.arange(0, len(t), step), len(t) - 1, key, action_frames, extra])
    series = np.column_stack([t, alpha, beta, force, torque, clearance, work, guide])
    return dict(
        **info,
        count=len(ids),
        values=encode(series[ids], "<f4"),
        marks=np.searchsorted(ids, key).tolist(),
        status=r["status"],
        failures=r["violations"],
        delivery=r["delivery"],
        elapsed=r["elapsed_ps"],
        steps=r["steps"],
        positive=r["motor_positive_ev"],
        load=r["load_ev"],
        supply=r["motor_positive_ev"] + max(0, -r["change_ev"]),
        goal=trial["load"],
        cold=trial["cold"],
        input_teeth=trial["pitches"],
        speed=trial["pitch_ps"],
        step=r["dt_ps"] * 1000,
        peak=r["peak_input_pn_nm"],
    )


def session(path, label, record=None):
    r = json.loads((path / "result.json").read_bytes()) if record is None else record
    if (
        r["assembly"] != geometry.RAW
        or r["protocol"] != study.PIN
        or r["support"] != shafts.PIN
        or not 1 <= len(r["launches"]) <= 8
    ):
        raise ValueError("Expected a measured right-angle experiment")
    m = r["design"]
    shifts = geometry.assembly().offsets(geometry.Mount(**m["mount"]))
    items = []
    for i, trial in enumerate(r["launches"]):
        name = f"launch-{i + 1}.npz"
        file = path / name
        if (
            trial["trace"] != name
            or trial["design"] != m
            or trial.get("motor") != r.get("motor")
            or file.is_symlink()
            or digest(file) != r["files"][name]
        ):
            raise ValueError("Changed trace or mounting")
        items.append(
            dict(
                label=label,
                design=m,
                gates=r["gates"],
                offsets=np.array(shifts).tolist(),
                **sample(file, trial),
            )
        )
    return items


def render(items, out):
    if not 1 <= len(items) <= 20:
        raise ValueError("Expected a small number of measured launches")
    payload = dict(rotors=bodies(), trials=items, source=geometry.RAW, support=shafts.PIN)
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    text = TEMPLATE.read_text()
    if text.count("__MEASUREMENTS__") != 1 or text.count("__CREDIT__") != 1:
        raise ValueError("Incomplete viewer")
    text = text.replace("__CREDIT__", html.escape(resources.MOORE_NOTICE.read_text()))
    text = text.replace("__MEASUREMENTS__", data)
    with Path(out).open("x", encoding="utf8") as f:
        f.write(text)
