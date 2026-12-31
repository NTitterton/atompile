"""Use LAMMPS with both hubs clamped to the measured position of a rigid force peak."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from atompile import peak_contacts as rules

from . import loaded_pair as pair

solver, engine, check = pair.solve, pair.stationary, rules.force


class Fixed(solver.Fixture):
    """Constrain the last coordinate throughout the scaled solve and gradient refinement."""

    def positions(self, q):
        if q[-1] != 0.0:
            raise ValueError("Both angular coordinates must remain fixed")
        return super().positions(q)

    def gradient(self, q, x, f, load):
        if load or q[-1] != 0.0:
            raise ValueError("No applied torque or hub motion during a fixed hold")
        g = super().gradient(q, x, f, load)
        # The metric is block diagonal with a separate scalar for rotation.
        # Keep the zero gradient only in that direction. Arm forces are retained.
        g[-1] = 0.0
        return g


def shifted(compute, body, y):
    """Translate only the follower. The measured support is minus the energy gradient."""
    readings = []
    for axis in range(3):
        values = []
        for h in rules.PROBES:
            energies = []
            for dx in (-h, h):
                x = y.copy()
                x[body.n :, axis] += dx
                energies.append(compute(x)[0])
            values.append(float((energies[0] - energies[1]) * check.NN / (2 * h)))
        readings.append(values)
    return readings


def configure(cfg, library):
    sim = pair.Simulator.local()
    known = cfg["engine"]
    if (
        pair.digest(sim.binary) != known["binary"]
        or pair.digest(sim.potential) != known["potential"]
        or pair.digest(library) != known["library"]
        or known["version"] != pair.VERSION
    ):
        raise ValueError("Unexpected force engine")
    return sim


def body(mesh, event):
    fixture = Fixed.build(mesh, event["pose"])
    if fixture.axis.tolist() != rules.AXIS:
        raise ValueError("Different spacing")
    return fixture


def state_digest(raw):
    return hashlib.sha256(raw).hexdigest()


def simulate(sim, library, frame, event=None):
    transform = solver.Change(frame)
    x = frame.positions(frame.zeros())
    with engine.forces(sim, pair.pieces(frame, x), path=library) as first:
        if first.version != pair.VERSION:
            raise ValueError("Unexpected engine version")
        e0, f0 = first.compute(x)
        start = check.evaluate(frame, x, f0)
        mismatch = None if event is None else rules.rigid_consistency(event, start["contact"])
        q, opt = solver.minimize(first.compute, frame, transform, 0.0, maxiter=1200)
        y = frame.positions(q)
        e1, f1 = first.compute(y)
    if (
        not np.array_equal(x[frame.hub], y[frame.hub])
        or opt["turn_rad"] != 0
        or abs(e0 - opt["initial_eV"]) > 2e-6
        or abs(e0 - e1 - opt["drop_eV"]) > 2e-6
    ):
        raise ValueError("Changed hub coordinates or inconsistent energy")
    for stage in ("coarse", "refine"):
        if opt[stage].pop("torque_error_pN_nm") != 0:
            raise ValueError("Unprojected angular gradient")
    with engine.forces(sim, pair.pieces(frame, y), path=library) as fresh:
        if fresh.version != pair.VERSION:
            raise ValueError("Unexpected fresh engine")
        e, f = fresh.compute(y)
        final = check.evaluate(frame, y, f)
        shifts = shifted(fresh.compute, frame, y)
        rotations = pair.energy_derivatives(fresh.compute, frame, y)
    differences = rules.derivatives(final, shifts, rotations)
    raw = pair.encode(y, f)
    return dict(
        stop=None,
        state=state_digest(raw),
        reconstruction_error=mismatch,
        start=start,
        final=final,
        shifts_nN=shifts,
        rotations=rotations,
        differences=differences,
        solver=opt,
        energy_eV=e,
        fresh_energy_eV=abs(e - e1),
        fresh_force_eV_A=float(np.max(abs(f - f1))),
    ), raw


def recover(frame, row, raw):
    if row["stop"] is not None:
        if raw is not None or row["state"] is not None:
            raise ValueError("Unexpected stopped state")
        return
    if (
        not isinstance(raw, bytes)
        or len(raw) != 48 * len(frame.hub)
        or state_digest(raw) != row["state"]
    ):
        raise ValueError("Different coordinates or force bytes")
    arr = np.frombuffer(raw, "<f8").reshape(-1, 6)
    x = arr[:, :3].copy()
    f = arr[:, 3:].copy()
    base = frame.positions(frame.zeros())
    if (
        not np.array_equal(x[frame.hub], base[frame.hub])
        or not np.isfinite(arr).all()
        or check.evaluate(frame, x, f) != row["final"]
    ):
        raise ValueError("Unable to reconstruct the relaxed contact")
    if abs(row["solver"]["initial_eV"] - row["energy_eV"] - row["solver"]["drop_eV"]) > 4e-6 or row[
        "flags"
    ] != rules.grade(row):
        raise ValueError("Inconsistent endpoint or flags")


def measure(sim, library, meshes, event, target):
    frame = body(meshes[target], event)
    key = list(event["key"]) + [target]
    try:
        data, raw = simulate(sim, library, frame, event)
    except ValueError as exc:
        if str(exc) not in pair.FAILURES:
            raise
        data, raw = dict(stop=str(exc), state=None), None
    row = dict(key=key, event=rules.stamp(event), **data, flags=rules.grade(data))
    recover(frame, row, raw)
    return row, raw


def control(sim, library):
    rigid = pair.seat(pair.CONTROL, 0.125, 1)
    old = pair.placed(pair.CONTROL, 0.125, rigid["lag"])
    frame = Fixed(old.driver, old.follower, old.axis)
    data, raw = simulate(sim, library, frame)
    flags = rules.grade(data)
    row = dict(key=[pair.CONTROL, 0.125, 1], event=None, **data, flags=flags)
    recover(frame, row, raw)
    if flags or not math.isclose(rigid["support_nN"], rules.support(data["start"]), abs_tol=1e-8):
        raise ValueError("Calibration failed", flags, row["differences"])
    return row
