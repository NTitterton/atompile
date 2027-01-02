"""Use the exact Loaded Mesh solve and energy audit on any checked indexed rim.

The historical implementation restricts placement to three drawings and is
pinned by the calibration. The solve and audit bodies are kept identical.
The tests compare their source and the controls replay physical observations.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from atompile import mesh_state as check
from atompile.flexible_finals import SITES, wheel
from nanollm.gears import stationary

from . import loaded_mesh as solve
from . import tooth_scan as scan
from .loaded_pair import FAILURES, VERSION, encode, energy_derivatives, pieces


def placed(name, turn, lag):
    mesh, _ = scan.p.assembly(wheel(name))
    if type(lag) is not float or not abs(lag) <= 0.35:
        raise ValueError("Invalid initial lag")
    pose = scan.t.coordinates(mesh, turn, lag)
    fixture = solve.Fixture.build(mesh, pose)
    if len(fixture.hub) != SITES:
        raise ValueError("Different pair size")
    return fixture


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
