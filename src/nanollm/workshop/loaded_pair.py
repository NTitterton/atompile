"""Direct atomistic contact under a steady output moment, one independent pose at a time."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import mesh_state as check
from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.geometry import Atoms
from nanollm.lammps import POTENTIAL_SHA256, Simulator

from . import loaded_mesh as solve
from . import tooth_scan as scan

d = scan.m.s
LIBRARY = "255c9fd7b8fff3dda4c5e4fec6122a37762785945e42937ffc4368f09a997e95"
VERSION = 20250722
CONTROL = "963.reference"
UNIFORM = "0" * 16
INDEXED = "3010100233132320"
FAILURES = (
    "Excessive displacement or invalid coordinates",
    "Non-finite state",
    "Non-finite energy",
    "Non-finite potential",
    "Atoms moved during static measurement",
    "Invalid load or gradient",
    "Unstable final refinement",
    "Interpenetrating components",
    "No close atom pairs",
)
PILOT = Path("reports/mesh-control.json")


def header(library):
    if digest(library) != LIBRARY:
        raise ValueError("Unexpected LAMMPS library")
    scripts = (solve, solve.sector_metric, stationary, scan, scan.t, scan.p, scan.m, d, check)
    return dict(
        lammps=VERSION,
        binary=LIBRARY,
        potential=POTENTIAL_SHA256,
        implementation=digest(Path(__file__)),
        sources={m.__name__: digest(Path(m.__file__)) for m in scripts},
    )


@lru_cache(maxsize=3)
def gears(name):
    if name == CONTROL:
        return d.fleet()[0][name]["fixed"].machine
    if name not in (UNIFORM, INDEXED):
        raise ValueError("Unexpected drawing")
    return scan.p.assembly(name)[0]


def seat(name, turn, sign):
    if (
        not (type(turn) in (int, float) and 0 <= turn < 16)
        or type(sign) is not int
        or sign not in (1, -1)
    ):
        raise ValueError("Wrong input phase or load sign")
    data = scan.portion(gears(name), np.array([turn], dtype=float), True)[0]
    return asdict(scan.t.Point(*data[int(sign < 0)]))


def placed(name, turn, lag):
    mesh = gears(name)
    if type(lag) is not float or not abs(lag) <= 0.35:
        raise ValueError("Invalid initial lag")
    pose = scan.t.coordinates(mesh, turn, lag)
    return solve.Fixture.build(mesh, pose)


def pieces(frame, x):
    return Atoms(frame.driver.z, x[: frame.n]), Atoms(frame.follower.z, x[frame.n :])


def encode(x, f):
    data = np.column_stack((x, f)).astype("<f8", copy=False)
    if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all():
        raise ValueError("Invalid atom records")
    return data.tobytes()


def energy_derivatives(compute, frame, y):
    """Moments holding the pair in place, from energies alone in a fresh engine."""
    readings = []
    for body, center in ((slice(0, frame.n), 0.0), (slice(frame.n, None), frame.axis)):
        values = []
        for half in (1e-4, 5e-5):
            energies = []
            for h in (-half, half):
                x = y.copy()
                x[body] = solve.parts.rotate(y[body] - center, h) + center
                energies.append(float(compute(x)[0]))
            values.append((energies[1] - energies[0]) / (2 * half) * check.EV_TO_PN_NM)
        readings.append(
            dict(differences_pN_nm=values, extrapolated_pN_nm=(4 * values[1] - values[0]) / 3)
        )
    return readings


def measure(sim, library, name, turn, sign, rigid):
    request = dict(drawing=name, turn=turn, sign=sign, rigid=rigid, load_pN_nm=scan.t.torque(sign))
    if rigid["reason"]:
        return dict(**request, stop="no rigid seat", state=None), None
    frame = placed(name, turn, rigid["lag"])
    x = frame.positions(frame.zeros())
    transform = solve.Change(frame)
    try:
        with stationary.forces(sim, pieces(frame, x), path=library) as lib:
            if lib.version != VERSION:
                raise ValueError("Unexpected AIREBO build")
            e0, f0 = lib.compute(x)
            initial = check.evaluate(frame, x, f0)
            q, report = solve.minimize(lib.compute, frame, transform, request["load_pN_nm"])
            y = frame.positions(q)
            old_e, old_f = lib.compute(y)
        with stationary.forces(sim, pieces(frame, y), path=library) as fresh:
            e, f = fresh.compute(y)
        stats = check.evaluate(frame, y, f)
    except ValueError as err:
        if str(err) not in FAILURES:
            raise
        return dict(**request, stop=str(err), state=None), None
    if (
        abs(report["initial_eV"] - e0) > 2e-6
        or abs(
            report["drop_eV"]
            - (e0 - e + report["turn_rad"] * request["load_pN_nm"] / check.EV_TO_PN_NM)
        )
        > 2e-6
        or abs(report["turn_rad"] - stats["follower"]["angle_rad"]) > 1e-11
        or abs(initial["contact"]["input_pN_nm"] - rigid["input_pN_nm"]) > 1e-6
        or abs(initial["contact"]["support_nN"] - rigid["support_nN"]) > 1e-8
        or abs(initial["contact"]["gap"] - rigid["gap"]) > 1e-8
    ):
        raise ValueError("Inconsistent start, rotation or applied work")
    raw = encode(y, f)
    outcome = dict(
        **request,
        stop=None,
        state=hashlib.sha256(raw).hexdigest(),
        solver=report,
        start=initial,
        final=stats,
        energy_eV=e,
        lag=rigid["lag"] + stats["follower"]["angle_rad"] / (math.pi / 8),
        fresh_energy_eV=abs(e - old_e),
        fresh_force_eV_A=float(np.max(np.abs(f - old_f))),
    )
    return outcome, raw


def audit(sim, library, record, raw):
    if record["stop"] is not None:
        if record["state"] is not None or raw is not None:
            raise ValueError("Unexpected atom fields after stop")
        return dict(stop=record["stop"])
    frame = placed(record["drawing"], record["turn"], record["rigid"]["lag"])
    n = len(frame.hub)
    if len(raw) != 48 * n or hashlib.sha256(raw).hexdigest() != record["state"]:
        raise ValueError("Changed state")
    data = np.frombuffer(raw, dtype="<f8").reshape(n, 6)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite coordinates or forces")
    y = data[:, :3].copy()
    f = data[:, 3:].copy()
    if check.evaluate(frame, y, f) != record["final"]:
        raise ValueError("Changed endpoint forces")
    with stationary.forces(sim, pieces(frame, y), path=library) as engine:
        if engine.version != VERSION:
            raise ValueError("Different build")
        e, g = engine.compute(y)
        if abs(record["energy_eV"] - e) > 2e-6 or np.max(np.abs(f - g)) > 2e-6:
            raise ValueError("Cannot recover the physical state")
        derivatives = energy_derivatives(engine.compute, frame, y)
    observed = record["final"]
    error = max(
        abs(observed[k]["total_pN_nm"] - v["extrapolated_pN_nm"])
        for k, v in zip(("driver", "follower"), derivatives, strict=True)
    )
    return dict(
        sites=n,
        error_pN_nm=error,
        derivatives=derivatives,
        stop=None,
        energy_error_eV=abs(e - record["energy_eV"]),
        force_error_eV_A=float(np.max(np.abs(f - g))),
    )


def reference(library):
    """A different follower and tooth program. It is absent from the scored pair."""
    source = header(library)
    sim = Simulator.local()
    point = seat(CONTROL, 0.125, 1)
    row, raw = measure(sim, library, CONTROL, 0.125, 1, point)
    verification = audit(sim, library, row, raw)
    return dict(source=source, row=row, audit=verification), raw
