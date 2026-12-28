"""Join Fixed Torque angles with S8 and H16 drawings without loading a simulator."""

from __future__ import annotations

import math
from itertools import islice

import numpy as np

from nanollm.gears import dynamics, parts
from nanollm.rival import game, session
from nanollm.transmission.torque import COLUMNS

CASES = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")


def records(db, table, **options):
    for batch in db.batches(table, "test", **options):
        yield from batch.to_pylist()


def single(db, table, **query):
    rows = [r for r in records(db, table) if all(r[k] == v for k, v in query.items())]
    if len(rows) != 1:
        raise ValueError(f"Expected one {table} row for {query}, found {len(rows)}")
    return rows[0]


def read(db, installation, design, case):
    """Read one complete saved launch, including irregular and early stop samples."""
    match = dict(id=installation, design=design)
    p = single(db, "panels", **match)
    m = single(db, "measurements", **match, case=case)
    if m["status"] == "unseated":
        raise ValueError("An unseated launch has no motion")
    n = count(m)
    return p, m, samples(m, records(db, "motion", offset=m["motion_start"], take=n))


def count(m):
    n = m["samples"]
    if (
        type(n) is not int
        or n < 0
        or n > 4 * m["pitches"] + 7
        or (n == 0) != (m["status"] == "unseated")
    ):
        raise ValueError("Invalid sample count")
    return n


def samples(m, stream):
    n = count(m)
    rows = list(islice(stream, n))
    if len(rows) != n or any(r[k] != m[k] for r in rows for k in ("id", "design", "case")):
        raise ValueError("Wrong trajectory at measurement offset")
    return rows


def launches(db):
    """Stream (panel, measurement, samples) in file order. Keep unseated starts with zero samples."""
    pending = {}
    for row in records(db, "panels"):
        key = row["id"], row["design"]
        if key in pending:
            raise ValueError("Duplicate panel")
        pending[key] = row, set(CASES)
    offset = 0
    motion = records(db, "motion")
    for m in records(db, "measurements"):
        key = m["id"], m["design"]
        if key not in pending or m["case"] not in pending[key][1] or m["motion_start"] != offset:
            raise ValueError("Missing panel, repeated start or invalid motion offset")
        panel, remaining = pending[key]
        remaining.remove(m["case"])
        rows = samples(m, motion)
        offset += len(rows)
        yield panel, m, rows
    if any(t for _, t in pending.values()) or next(motion, None) is not None:
        raise ValueError("Missing launch or extra sample")


def check(mesh, panel, m, rows):
    """Check the two shaft centers, orientation, direction and sampling before export."""
    session.configure()
    build = panel["build"]
    a, b = mesh.driver, mesh.follower
    if m["case"] not in CASES or (build["driver"], build["follower"]) != (0, 59):
        raise ValueError("Expected a Fixed Torque launch")
    request = game.Installation(**panel["installation"]).trials()[CASES.index(m["case"])]
    if (
        m["driver_start"] != request["start"]
        or m["clock"] != (build["clock"] - request["start"]) % b.teeth
        or m["cold"] != request["cold"]
        or m["span_angstrom"] != build["span"] + request["span_delta"]
        or m["axial_angstrom"] != build["axial"] + request["axial_delta"]
        or any(m[k] != request[k] for k in ("load_pn_nm", "pitch_ps", "scale"))
    ):
        raise ValueError("Measurement and installed drawing disagree")
    for key, rotor in (("driver", a), ("follower", b)):
        if not math.isclose(
            m[key + "_inertia_ev_ps2"], rotor.inertia * dynamics.INERTIA_CONVERSION, rel_tol=1e-10
        ):
            raise ValueError("Drawing inertia differs from the motor record")
    z = np.array([[r[k] for k in COLUMNS] for r in rows], dtype=float)
    steps = np.array([r["step"] for r in rows])
    t, x, y, u, v, work = z[:, :6].T
    target = math.copysign(a.period / m["pitch_ps"], m["load_pn_nm"])
    start = 0 if m["cold"] else target
    phase = x / a.period + (y - (math.pi + b.period * (m["clock"] + 0.5))) / b.period
    if (
        not np.isfinite(z).all()
        or steps[0] != 0
        or steps[-1] != m["steps"]
        or np.any(np.diff(steps) <= 0)
        or not m["dt_ps"] > 0
        or not np.allclose(t, steps * m["dt_ps"], atol=1e-10, rtol=0)
        or not np.allclose(phase, z[:, 13], atol=1e-10, rtol=0)
        or np.any(np.diff(work) < 0)
        or not np.allclose(
            [x[0], u[0], v[0], work[0], phase[0], t[-1], work[-1], x[-1], y[-1] - y[0]],
            [
                0,
                start,
                -mesh.ratio * start,
                0,
                m["initial_phase_teeth"],
                m["elapsed_ps"],
                m["load_work_ev"],
                math.tau * m["driver_turns"],
                math.tau * m["follower_turns"],
            ],
            atol=1e-10,
            rtol=1e-10,
        )
    ):
        raise ValueError("Invalid angles, times or speeds in the retained motion")


def frames(drawings, p, m, rows):
    """Use actual shaft rates. Sparse angle differences would miss the speed fluctuations."""
    from ase import units

    from .ase import gear_start

    if m["status"] == "unseated":
        if rows:
            raise ValueError("Unseated launch has motion")
        return
    design = m["design"]
    if p["id"] != m["id"] or p["design"] != design:
        raise ValueError("Different panel and measurement")
    build = p["build"]
    start = m["driver_start"]
    if type(start) is not int or start not in range(8):
        raise ValueError("Invalid starting tooth")
    mesh = parts.Mesh(
        drawings.driver(build["driver"], start), drawings.parts_by_cut["H16", build["follower"]]
    )
    check(mesh, p, m, rows)
    launch = dict(
        m,
        mesh=mesh.key,
        start=start,
        register=build["clock"],
        candidate=design,
        sigma_multiplier=m["scale"],
        cold_start=m["cold"],
        driver_cut=build["driver"],
        follower_cut=build["follower"],
    )
    first, bonds = gear_start(drawings, launch)
    span, axial = m["span_angstrom"], m["axial_angstrom"]
    first.set_masses(np.where(first.numbers == 1, 1.008, 12.011))
    first.info.update(
        design=design,
        status=m["status"],
        admissible=m["admissible"],
        torque_pn_nm=m["torque_pn_nm"],
    )
    for row in rows:
        left, right = mesh.place((row["driver_rad"], row["follower_rad"], span, axial))
        atoms = first.copy()
        atoms.positions[:] = np.vstack((left.xyz, right.xyz))
        if row["step"] == 0 and not np.allclose(
            atoms.positions, first.positions, rtol=0, atol=1e-10
        ):
            raise ValueError("Initial angle differs from the seated pose")
        velocities = np.zeros_like(atoms.positions)
        # Both positive rotations are about +z. The follower axis passes through (span,0,axial).
        for segment, center, rate in (
            (slice(0, len(left)), 0, row["driver_rad_ps"]),
            (slice(len(left), None), span, row["follower_rad_ps"]),
        ):
            velocities[segment, 0] = -rate * atoms.positions[segment, 1]
            velocities[segment, 1] = rate * (atoms.positions[segment, 0] - center)
        atoms.set_velocities(velocities / (1000 * units.fs))
        atoms.info.update(row)
        yield atoms, bonds.copy()
