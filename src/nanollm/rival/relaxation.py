"""Continue static equilibrium searches from a pinned, already measured minimum."""

import json
import math
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from atompile.fetch import digest
from nanollm import lammps
from nanollm.gears import stationary
from nanollm.mechanics import EV_TO_PN_NM

from . import game, loading
from . import seating as seat
from .seat_tables import key

PIN = "97aaa21aae2335ab1dcc1751c04e430286409dd73bcfa533364129bdaabef73c"
CONFIG = game.ROOT / "configs/static-relax.json"


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different relaxation protocol")
    opt = json.loads(CONFIG.read_bytes())
    if opt["settings"] != loading.PIN:
        raise ValueError("Changed force or contact criteria")
    return opt


def eligible(result):
    return (
        result["status"] == "measured"
        and not result["accepted"]
        and result["failed"] == ["free_force"]
    )


def extend(frame, previous, compute):
    """Translate the chart and optimizer objective only. Record original energies and angles."""
    cfg = settings()
    opt = loading.cfg()["solver"]
    hist = previous["history"]
    i = int(hist[:, 2].argmin())
    start = previous["loaded"]
    chart = seat.Chart(replace(frame, atoms=frame.placed(start)))
    load = frame.load / EV_TO_PN_NM
    e0, phi0, f0 = map(float, hist[i, :3])
    lo, hi = seat.bounds(frame, opt["budget"])
    if not lo < phi0 < hi:
        raise ValueError("Expected an interior starting angle")
    trace = []
    best = (f0, i, start, previous["final_force"])
    current = None

    def fitness(z):
        nonlocal best, current
        step, x = chart.point(z)
        phi = phi0 + step
        energy, force = compute(x)
        grad = chart.pull(step, x, force)
        current = seat.balance(frame, x, force)
        tilted = float(energy - phi * load)
        if not math.isfinite(tilted + current["free_ev_a"]) or not np.isfinite(grad).all():
            raise ValueError("Nonfinite force during a restart")
        if not trace and (
            abs(energy - e0) > 1e-5
            or not np.allclose(force, previous["final_force"], rtol=0, atol=1e-5)
        ):
            raise ValueError("The field does not reproduce the original endpoint")
        if tilted < best[0]:
            best = (tilted, len(hist) + len(trace), x.copy(), force.copy())
        trace.append(
            [
                energy,
                phi,
                tilted,
                current["free_ev_a"],
                current["mesh_pn_nm"],
                current["core_pn_nm"],
            ]
        )
        # Subtract before multiplying by the load, avoiding cancellation of the
        # absolute torsional energy in the optimizer's line search.
        return (energy - e0) - step * load, grad

    def stop(_):
        if (
            current["free_ev_a"] <= cfg["stop_ev_a"]
            and max(current["mesh_error_pn_nm"], current["core_error_pn_nm"]) <= opt["torque"]
        ):
            raise StopIteration

    result = minimize(
        fitness,
        np.zeros(chart.dim),
        method="L-BFGS-B",
        jac=True,
        callback=stop,
        bounds=[((lo - phi0) / seat.RADIANS, (hi - phi0) / seat.RADIANS)]
        + [(None, None)] * (chart.dim - 1),
        options=dict(maxiter=cfg["limit"], maxls=38, maxcor=16, ftol=2e-15, gtol=1e-8),
    )
    if result.nfev != len(trace) or int(result.nit) > cfg["limit"]:
        raise ValueError("Invalid continuation length")
    _, idx, x, f = best
    meta = dict(
        index=idx,
        iterations=int(result.nit),
        criterion=str(result.message),
        previous=key(previous),
        prefix=len(hist),
        extra=len(trace),
    )
    return meta, dict(
        start=previous["start"],
        force=previous["force"],
        loaded=x,
        final_force=f,
        history=np.vstack([hist, trace]),
    )


def verify_prefix(old, solver, fields):
    """Preserve the parent trajectory and permit the old optimum to win unchanged."""
    before = old["history"]
    after = fields["history"]
    pre = len(before)
    j = int(before[:, 2].argmin())
    selected = int(after[:, 2].argmin())
    if (
        solver["previous"] != key(old)
        or solver["prefix"] != pre
        or solver["extra"] != len(after) - pre
        or not 0 <= solver["iterations"] <= settings()["limit"]
        or solver["iterations"] >= solver["extra"]
        or solver["index"] != selected
        or not np.array_equal(after[:pre], before)
        or not all(np.array_equal(fields[k], old[k]) for k in ("start", "force"))
        or abs(after[pre, 0] - before[j, 0]) > 1e-5
        or after[pre, 1] != before[j, 1]
        or abs(after[pre, 3] - before[j, 3]) > 1e-5
        or selected < pre
        and not all(np.array_equal(fields[k], old[k]) for k in ("loaded", "final_force"))
    ):
        raise ValueError("Different restart point, measurements or optimizer budget")


def calculate(args, record, previous):
    if not eligible(record["receipt"]["result"]):
        raise ValueError("Only force tolerance failures get extra iterations")
    frame = loading.audit(args, record["receipt"], previous)
    sim = lammps.Simulator.local()
    with stationary.forces(sim, frame.placed(previous["loaded"])) as engine:
        if engine.version != loading.cfg()["version_lammps"]:
            raise ValueError("Different LAMMPS version")
        solver, arrays = extend(frame, previous, engine.compute)
    loading.install(sim, frame, arrays, loading.cfg()["probe_rad"])
    verify_prefix(previous, solver, arrays)
    return loading.measured(frame, solver, arrays), arrays
