"""Inspect a seated design under both drives from the portable files alone."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict

import numpy as np

from atompile.fetch import digest
from atompile.turns import write_player
from nanollm.gears import duty, panel, player
from nanollm.transmission import coupled


def _motion(values, row, load, sha256, powered):
    """The viewer holds a stopped design at its last pose. Never extend the measurements."""
    t, a, b, x, w = values.T
    turns = -math.copysign(1.0, load) * (b[-1] - b[0]) / math.tau
    if (
        not np.isfinite(values).all()
        or any(v[0] for v in (t, a, x, w))
        or np.any(np.diff(t.astype("<f4")) <= 0)
        or np.any(np.diff(w) < 0)
        or not math.isclose(t[-1], row["elapsed_ps"], abs_tol=1e-9)
        or not math.isclose(w[-1], row["load_work_ev"], abs_tol=1e-8)
    ):
        raise ValueError("Inconsistent motion or work")
    return dict(
        data=player.compact(values),
        passed=row["admissible"],
        failures=row.get("failures", []),
        status=row["status"],
        elapsed=t[-1],
        delivery=row["delivery_fraction"],
        peak=row["peak_reaction_nn"],
        turns=turns,
        work=w[-1],
        late=row.get("late_throughput") if powered else None,
        credit=row["credit"] if powered else None,
        sha256=sha256,
    )


def _motor(trace, motor, mesh, pose):
    """Recompute the motor verdict and work on the complete trace before sampling."""
    if not np.allclose(trace[0, 1:3], pose[:2], rtol=0, atol=1e-12):
        raise ValueError("The two drives must start at the same pose")
    phase = trace[:, 1] / mesh.driver.period + (trace[:, 2] - math.pi) / mesh.follower.period
    if not np.allclose(phase - motor["clock"] - 0.5, trace[:, 13], rtol=0, atol=1e-10):
        raise ValueError("Changed rotor angles or phase")
    measured = coupled.metrics(trace, motor)
    for key, value in measured.items():
        same = (
            math.isclose(value, motor[key], abs_tol=1e-9, rel_tol=1e-9)
            if isinstance(value, float)
            else value == motor[key]
        )
        if not same:
            raise ValueError(f"Changed motor measurement {key}")
    end = len(trace) - 1
    x = trace[:, 14]
    # Keep the endpoints, the speed-test midpoint and the extrema of guide deflection.
    keep = np.unique(
        np.r_[np.linspace(0, end, min(end + 1, 2049), dtype=int), end // 2, x.argmin(), x.argmax()]
    )
    return trace[keep][:, [0, 1, 2, 14, 5]]


def read(folder):
    report, mesh, mount, brief = panel.open_pair(folder)
    settings = report["operation"]
    control = report["simulation"]
    design = json.loads((folder / "design.json").read_bytes())
    if (
        design.get("drive") != "steady_torque"
        or report["state"] != "loaded"
        or control["cold_start"]
    ):
        raise ValueError("Choose a seated steady-torque composition")
    pair_id = digest(folder / "pair.json")
    motor_id = digest(folder / "motor.json")
    motor = json.loads((folder / "motor.json").read_bytes())
    if (
        design != dict(report["source"], pair_sha256=pair_id, motor_sha256=motor_id)
        or motor["pair_sha256"] != pair_id
        or digest(folder / "motor.npz") != motor["trace_sha256"]
    ):
        raise ValueError("Changed design, motor or trajectory")
    expected = asdict(
        duty.Duty((brief.load,), brief.pitch, dt_ps=settings["max_dt_ps"], support_nn=brief.support)
    )
    expected["loads"] = list(expected["loads"])
    duration = settings["pitches"] * brief.pitch
    if (
        motor["version"] != "torque-and-support-v1"
        or motor["request"] != expected
        or motor["cold"]
        or motor["stiffness_n_m"] != 100
        or motor["damping_ratio"] != 0.3
        or motor["gain"] != 1
        or motor["ratio"] != mesh.ratio
        or motor["torque_pn_nm"] != brief.load * mesh.ratio
        or motor["pitches"] != settings["pitches"]
        or not math.isclose(motor["requested_steps"] * motor["dt_ps"], duration)
        or motor["initial_phase_teeth"] != control["initial_phase_teeth"]
        or motor["span_angstrom"] != mount.span
        or motor["axial_angstrom"] != mount.axial
        or motor["clock"] != mount.clock
        or control["load_pn_nm"] != brief.load
        or control["pitch_ps"] != brief.pitch
        or control["requested_pitches"] != settings["pitches"]
    ):
        raise ValueError("Different drive conditions")
    with np.load(folder / "motor.npz", allow_pickle=False) as npz:
        motion = npz["trace"]
        if tuple(npz["columns"]) != coupled.COLUMNS or motion.shape != (
            motor["steps"] + 1,
            len(coupled.COLUMNS),
        ):
            raise ValueError("Invalid motor columns or dimensions")
        powered = _motor(motion, motor, mesh, report["initial_pose_rad_rad_angstrom_angstrom"])
    fixed = player.samples(
        np.load(folder / "motion.npy", allow_pickle=False), mesh, control, bins=1024
    )
    fixed = np.column_stack((fixed[:, :3], np.zeros(len(fixed)), fixed[:, -1]))
    with np.load(folder / "geometry.npz", allow_pickle=False) as data:
        source = data["source_index"]
        n = int(data["driver_count"])
        shapes = [
            player.sites(mesh.driver, source[:n]),
            player.sites(mesh.follower, source[n:]),
        ]
    match = dict(
        operation=settings,
        teeth=[mesh.driver.teeth, mesh.follower.teeth],
        origins=[mesh.driver.origin, mesh.follower.origin],
        duration=duration,
        torque=motor["torque_pn_nm"],
    )
    pair = dict(
        span=mount.span,
        axial=mount.axial,
        clock=mount.clock,
        codes=design["codes"],
        motor=_motion(powered, motor, brief.load, motor_id, True),
        fixed=_motion(fixed, control, brief.load, pair_id, False),
    )
    return match, shapes, pair


def export(folders, output, labels=None):
    if not 1 <= len(folders) <= 16 or output.suffix.lower() != ".html":
        raise ValueError("Choose one to sixteen motor designs and an .html file")
    if labels is None:
        labels = [f.name.replace("_", " ").replace("-", " ").capitalize() for f in folders]
    if len(labels) != len(folders) or len(set(labels)) != len(folders) or not all(labels):
        raise ValueError("Give each design a different label")
    shapes, arms, designs, names = {}, {}, {}, {}
    spec = None
    for i, (folder, label) in enumerate(zip(folders, labels, strict=True)):
        setting, rotors, pair = read(folder)
        if spec and spec != setting:
            raise ValueError("Use the same parent gears and duty for each design")
        spec = setting
        key = f"p{i}"
        names[key] = label
        arms[key] = [f"{key}/driver", f"{key}/follower"]
        shapes.update(zip(arms[key], rotors, strict=True))
        designs[key] = pair
    digests = [p[k]["sha256"] for p in designs.values() for k in ("motor", "fixed")]
    data = dict(
        manifest=hashlib.sha256("".join(digests).encode("ascii")).hexdigest(),
        local=dict(spec, names=names),
        cases=[dict(setup=0, start=0, load=spec["operation"]["load_pn_nm"], designs=designs)],
        arms=arms,
        shapes=shapes,
    )
    write_player(data, output)
    return designs
