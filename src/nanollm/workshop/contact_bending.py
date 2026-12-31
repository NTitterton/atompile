"""Run the AIREBO calculation in a common box with the gears beyond the cutoff."""

from __future__ import annotations

import base64

import numpy as np

from atompile import contact_bending as api

from . import peak_contacts as sim


def shift(x, span):
    # Translate both bodies by the same offset so the box radius stays below 240 A.
    return x - np.array([span / 2, 0.0, 0.0])


def frame(shapes, key):
    name, span = key
    if key not in api.KEYS:
        raise ValueError("Wrong isolated reference")
    return sim.Fixed(shapes["S8"], shapes[name], np.array([span, 0.0, 0.0]))


def force(engine, library, body, x):
    api.clearance(x, body.n)
    y = shift(x, body.axis[0])
    with sim.engine.forces(engine, sim.pair.pieces(body, y), path=library) as f:
        if f.version != sim.pair.VERSION:
            raise ValueError("Wrong engine")
        energy, gradient = f.compute(y)
    if not np.isfinite(energy) or not np.isfinite(gradient).all():
        raise ValueError("Invalid force measurement")
    return float(energy), gradient


def relax(engine, library, shapes, key):
    body = frame(shapes, key)
    span = key[1]
    start = body.positions(body.zeros())
    closest = api.clearance(start, body.n)
    parts = sim.pair.pieces(body, shift(start, span))
    change = sim.solver.Change(body)
    with sim.engine.forces(engine, parts, path=library) as field:
        if field.version != sim.pair.VERSION:
            raise ValueError("Wrong engine")

        def compute(x):
            nonlocal closest
            closest = min(closest, api.clearance(x, body.n))
            return field.compute(shift(x, span))

        q, opt = sim.solver.minimize(compute, body, change, 0.0, maxiter=1200)
        y = body.positions(q)
        e1, f1 = compute(y)
    energy, forces = force(engine, library, body, y)
    raw = sim.pair.encode(y, forces)
    return dict(
        key=list(key),
        min_separation_A=closest,
        sha256=sim.state_digest(raw),
        binary=base64.b64encode(raw).decode("ascii"),
        energy_eV=energy,
        fresh_energy_eV=abs(e1 - energy),
        fresh_force_eV_A=float(np.max(abs(f1 - forces))),
        solver=opt,
    )


def separate(sample, span):
    if span not in api.SPANS or not sample.row["valid"] or sample.stage != "relaxed":
        raise ValueError("Unexpected body, separation or status")
    a = sample.assembly
    far = sim.Fixed(a.driver, a.follower, np.array([span, 0.0, 0.0]))
    x = sample.values[:, :3].copy()
    x[far.n :] += far.axis - a.axis
    return far, x


def check(engine, library, sample):
    values = []
    for span in api.SPANS:
        far, x = separate(sample, span)
        e, f = force(engine, library, far, x)
        values.append(
            dict(
                span_A=span,
                separation_A=api.clearance(x, far.n),
                energy_eV=e,
                follower_eV_A=f[far.n :].sum(axis=0).tolist(),
            )
        )
    return values
