"""Build a new rigid contact model from each verified pair of isolated minima."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace

import numpy as np

from atompile import held_peaks
from atompile import prepared_launch as study
from nanollm.gears import dynamics, parts

from . import angle_tolerance as drive
from . import start_angle as seats

f = drive.f


def new_mesh(pair, name, points):
    wheels = []
    for original, part, x in zip((pair.driver, pair.follower), ("S8", name), points, strict=True):
        size, pin = held_peaks.SHAPES[part]
        if f.signature(original) != pin or x.shape != (size, 3) or not np.isfinite(x).all():
            raise ValueError("Different starting rotor, sites or coordinates")
        atoms = parts.Atoms(original.atoms.numbers, x.copy())
        wheels.append(replace(original, atoms=atoms))
    return parts.Mesh(*wheels)


def moments(pair):
    return [
        dict(sha256=f.signature(r), inertia_amu_A2=r.inertia) for r in (pair.driver, pair.follower)
    ]


def cross_check(cfg, rows, records, pairs):
    """Compare the rigid kernel with an independent sum over atom pairs at known poses."""
    seen = []
    omitted = []
    for i, (row, answer) in enumerate(zip(rows, records, strict=True)):
        if row["id"] != i or any(
            row[k] != answer[k]
            for k in ("id", "source", "position", "alignment", "direction", "drawing")
        ):
            raise ValueError("Different order of frozen controls")
        if answer["flags"]:
            omitted.append(i)
            continue
        mesh = pairs[row["drawing"]]
        span, _, axis = cfg["shafts_A"]
        obs = mesh.contacts([row["driver_rad"], row["follower_rad"], span, axis])
        if obs.shape != (8,) or not np.isfinite(obs).all():
            raise ValueError("Invalid rigid calculation")
        point = [0.0] * 6 + obs[:6].tolist() + [float(obs[7]), 0.0]
        force = study.base.force(point)
        error = study.peaks.rigid_consistency(dict(peak=point, rigid_nN=force), answer["contact"])
        if (
            error > cfg["contact_tolerance"]
            or abs(force - answer["B_nN"]) > cfg["contact_tolerance"]
        ):
            raise ValueError("Different frozen support force")
        seen.append([i, error, abs(force - answer["B_nN"])])
    if len(seen) != cfg["control_eligible"] or len(seen) + len(omitted) != cfg["control_poses"]:
        raise ValueError("Wrong number of frozen checks")
    return dict(
        cases=seen,
        excluded=omitted,
        max_field_error=max(r[1] for r in seen),
        max_support_error_nN=max(r[2] for r in seen),
    )


def setup(rig, case, step):
    pair, mount, req = f.rows.setup(rig, case, f.mode(step))
    mesh, span, axial, clock = f.rows.duty.prepare(pair, mount, req)
    if (span, axial, req.scale) != (81.5, -5.75, 1.0) or req.start != rig.position % 8:
        raise ValueError("Different axes or contact scale")
    return mesh, span, axial, clock


def scan(rig, case, prior):
    mesh, span, axial, clock = setup(rig, case, study.base.PANELS[0])
    positions, missing = seats.angles(mesh, span, axial, clock, 1.0)
    equilibria = [positions[k] for k in study.base.seat.LEVELS]
    paths = {}
    for target in study.angles(equilibria, prior).values():
        if target is None or target.hex() in paths:
            continue
        arc = np.linspace(positions[0], target, study.base.seat.SAMPLES)
        paths[target.hex()] = mesh.contacts(mesh.poses(0, clock + arc, span, axial)).tolist()
    view = dict(equilibria=equilibria, missing=missing, paths=paths)
    study.inspect(view, prior)
    return view


def control(mesh, prior, clock, angle):
    """Retain the same physical drag coefficient. The velocity decay depends on inertia."""
    if (
        prior["cold"] is not True
        or prior["clock"] != clock
        or prior["request"]["scale"] != 1.0
        or prior["ratio"] != mesh.ratio
        or (prior["span_angstrom"], prior["axial_angstrom"]) != (81.5, -5.75)
        or abs(prior["torque_pn_nm"]) != 535
        or prior["gain"] != 1
        or not math.isfinite(prior["drag_ev_ps"])
        or prior["drag_ev_ps"] <= 0
    ):
        raise ValueError("Unexpected motor control")
    factor = dynamics.INERTIA_CONVERSION
    return dict(
        prior,
        driver_inertia_ev_ps2=mesh.driver.inertia * factor,
        follower_inertia_ev_ps2=mesh.follower.inertia * factor,
        initial_phase_teeth=angle,
    )


def measure(mesh, source, choices, again=False):
    order = study.METHODS[::-1] if again else study.METHODS
    rows = {}
    for name in order:
        theta = choices[name][0]
        if theta is None:
            row = None
        else:
            trace = drive.integrate(mesh, source, theta)
            if len(trace) == 1:
                row = dict(
                    initial=trace[0].tolist(),
                    intervals=[],
                    trace=hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest(),
                )
            else:
                row = drive.record(trace, source)
            del trace
        study.score(row, choices[name], source, mesh.follower.inertia)
        rows[name] = row
    return {m: rows[m] for m in study.METHODS}
