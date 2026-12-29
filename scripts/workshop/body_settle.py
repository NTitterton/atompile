"""Resolve residual forces after the recorded L-BFGS torsion tests.

Use only the local derivatives to choose additional displacements. Report the
actual potential and reactions of fresh LAMMPS instances at every endpoint.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from nanollm.gears import stationary
from nanollm.lammps import Simulator
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.workshop import body_cuts

if __package__:
    from . import body_twist as initial
else:
    import body_twist as initial

PRIOR = Path("reports/body-twist.json")
BASELINE = "de6f936b29c292edce5a9d9ee75f7c2e996252a975db85dbb54e5459c0180947"
TARGET = 0.000025
LIMIT = 220


def settle(compute, change, start, mask, target=TARGET, limit=LIMIT):
    """Preconditioned conjugate directions with a local directional force probe."""
    if not (1e-9 <= target <= initial.TARGET and 0 < limit <= 500):
        raise ValueError("Invalid refinement")
    mobile = ~mask
    y = start.copy()
    energy, f = compute(y)
    g = change.pull(f[mobile].ravel())
    direction = g.copy()
    trace = [float(np.linalg.norm(f[mobile]))]
    for it in range(limit):
        if trace[-1] <= target:
            break
        if it % 50 == 0 or g @ direction <= 0:
            direction = g.copy()
        motion = change.step(direction).reshape(-1, 3)
        # The displacement at the probe is tiny on the scale of a bond.
        size = np.max(np.abs(motion))
        if not np.isfinite(size) or size <= 0:
            raise ValueError("No descent direction")
        probe = y.copy()
        delta = 1.0e-6 / size
        probe[mobile] += delta * motion
        _, near = compute(probe)
        curvature = float(np.sum(motion * (f[mobile] - near[mobile])) / delta)
        if not math.isfinite(curvature) or curvature <= 0:
            raise ValueError("Nonpositive curvature")
        step = float(g @ direction) / curvature
        trial = y.copy()
        trial[mobile] += step * motion
        if np.max(np.abs(trial - start)) > 0.002:
            raise ValueError("Moved beyond local refinement")
        e, t = compute(trial)
        if not np.isfinite(e) or not np.isfinite(t).all() or e > energy + 2e-7:
            raise ValueError("Invalid energy or force")
        new = change.pull(t[mobile].ravel())
        beta = max(0.0, float(new @ (new - g) / (g @ g)))
        direction = new + beta * direction
        y, energy, f, g = trial, e, t, new
        trace.append(float(np.linalg.norm(f[mobile])))
    return y, energy, f, trace


def point(sim, path, fields, change, prior):
    z, x, bonds, hub, rim = fields
    mask = hub | rim
    angle = prior["angle_deg"]
    start = initial.initial(x, hub, rim, angle)
    with initial.check_state(sim, path, z, start, hub) as engine:
        if engine.version != 20250722:
            raise ValueError("Wrong LAMMPS")
        stats, previous, _, _ = stationary.solve(
            engine.compute, start, mask, change, limit=initial.LIMIT, target=initial.TARGET
        )
    if stats != prior["solver"]:
        raise ValueError("Changed original minimization")
    with initial.check_state(sim, path, z, previous, hub) as engine:
        old_energy, old_force = engine.compute(previous)
        if (
            old_energy != prior["energy_eV"]
            or -initial.torque(previous[rim], old_force[rim]) != prior["holding_eV_per_rad"]
            or float(np.linalg.norm(old_force[~mask])) != prior["mobile_norm_eV_A"]
        ):
            raise ValueError("Different original forces")
        y, energy, f, trace = settle(engine.compute, change, previous, mask)
    if not np.array_equal(y[mask], start[mask]):
        raise ValueError("Moved a clamp")
    with initial.check_state(sim, path, z, y, hub) as engine:
        measured, repeat = engine.compute(y)
    fdelta = float(np.max(np.abs(f - repeat)))
    edelta = abs(measured - energy)
    if max(fdelta, edelta) > 2e-6 or measured - prior["energy_eV"] > 2e-7:
        raise ValueError("Final energy or force check failed")
    applied = -initial.torque(y[rim], repeat[rim])
    hub_load = -initial.torque(y[hub], repeat[hub])
    imbalance = abs(initial.torque(y, repeat))
    net = float(np.linalg.norm(np.sum(repeat, axis=0)))
    norm = float(np.linalg.norm(repeat[~mask]))
    after = initial.contacts(z, y, bonds)
    ok = (
        norm <= TARGET
        and imbalance <= 1e-5
        and net < 1e-6
        and all(q["lost_bonds"] == q["inner"] == 0 for q in (prior["initial_contacts"], after))
    )
    return dict(
        angle_deg=angle,
        energy_eV=measured,
        holding_eV_per_rad=applied,
        holding_pN_nm=applied * EV_TO_PN_NM,
        hub_eV_per_rad=hub_load,
        valid=ok,
        torque_imbalance_eV_per_rad=imbalance,
        net_eV_A=net,
        mobile_norm_eV_A=norm,
        maximum_refinement_A=float(np.max(np.linalg.norm(y - previous, axis=1))),
        iterations=len(trace) - 1,
        residuals_eV_A=trace,
        fresh_force_change_eV_A=fdelta,
        fresh_energy_change_eV=edelta,
        energy_drop_eV=prior["energy_eV"] - measured,
        final_contacts=after,
    )


def run(path):
    sim = Simulator.local()
    if initial.digest(PRIOR) != BASELINE or initial.digest(initial.DESIGNS) != initial.PIN:
        raise ValueError("Changed measurements")
    prior = json.loads(PRIOR.read_bytes())
    if prior["library"] != initial.digest(path) or prior["script"] != initial.digest(
        Path(initial.__file__)
    ):
        raise ValueError("Changed numerical implementation")
    drawings = json.loads(initial.DESIGNS.read_bytes())
    results = {}
    for k in initial.CASES:
        _, rotor = body_cuts.recover(drawings, k)
        fields = initial.fixture(rotor)
        _, x, bonds, hub, rim = fields
        change = stationary.Transform(stationary.springs(x, bonds, [], hub | rim))
        points = []
        for p in prior["results"][k]["points"]:
            r = point(sim, path, fields, change, p)
            points.append(r)
            print(k, r["angle_deg"], r["iterations"], r["valid"], flush=True)
        results[k] = dict(points=points, stiffness=initial.slopes(points))
    return dict(
        version="body-settle-v1",
        original=BASELINE,
        script=initial.digest(Path(__file__)),
        target_eV_A=TARGET,
        limit=LIMIT,
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=stationary.SHARED)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    a = parser.parse_args()
    if a.record and a.record.exists():
        parser.error("Choose a new report")
    doc = run(a.library)
    if a.verify and doc != json.loads(a.verify.read_bytes()):
        raise ValueError("Changed refinement")
    if a.record:
        with a.record.open("x", encoding="utf-8") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
            f.write("\n")
    for k, r in doc["results"].items():
        print(k, [v["torque_eV_per_rad2"] if v["valid"] else None for v in r["stiffness"]])


if __name__ == "__main__":
    main()
