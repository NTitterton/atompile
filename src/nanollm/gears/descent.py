"""Check sensitivity to short steepest-descent steps before free L-BFGS relaxation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.lammps import Simulator

from . import segment, stationary


def descend(compute, start, fixed, transform, *, steps=24, radius=0.02):
    """Armijo descent with a maximum Euclidean displacement for each atom in one step."""
    if steps <= 0 or not 0 < radius <= 0.05:
        raise ValueError("Invalid descent bounds")
    x = start.copy()
    energy, f = compute(x)
    free = ~fixed
    trace = [[energy, float(np.linalg.norm(f[free]))]]
    accepted = []
    for _ in range(steps):
        if trace[-1][1] < 1e-6:
            break
        move = transform.step(transform.pull(f[free].ravel())).reshape(-1, 3)
        slope = float(np.sum(f[free] * move))
        if slope <= 0 or not np.isfinite(slope):
            raise ValueError("Invalid descent direction")
        largest = float(np.max(np.linalg.norm(move, axis=1)))
        step = min(1.0, radius / largest)
        trial = x.copy()
        for _ in range(24):
            trial[free] = x[free] + step * move
            u, forces = compute(trial)
            residual = float(np.linalg.norm(forces[free]))
            trace.append([u, residual])
            if u <= energy - 1.0e-4 * step * slope:
                x, energy, f = trial, u, forces
                accepted.append([len(trace) - 1, step * largest])
                break
            step *= 0.5
        else:
            raise ValueError("Line search exhausted")
    return x, np.asarray(trace), accepted


def protocol():
    return dict(
        algorithm="armijo-spring",
        source=digest(Path(__file__)),
        steps=24,
        max_step_angstrom=0.02,
        fixed_during_descent="same end sites as free relaxation",
    )


def prepare(root, start, folder, limit=1000):
    frame = segment.from_pair(root, start)
    sim = Simulator.local()
    recipe = dict(**segment.inputs(root, start, sim), limit=limit)
    setup = protocol()
    out = folder / "relaxed.json"
    path = folder / "relaxed.npz"
    if out.exists():
        report = json.loads(out.read_bytes())
        if (
            report["recipe"] != recipe
            or report.get("preparation") != setup
            or report["sha256"] != digest(path)
        ):
            raise ValueError("Changed relaxation")
        return report
    folder.mkdir(parents=True, exist_ok=True)
    x = frame.xyz.copy()
    with stationary.forces(sim, frame.parts(x)) as engine:
        u, f = engine.compute(x)
        initial = dict(**segment.observe(frame, x, f), potential_ev=u)
        contacts = frame.stiff(x)
        change = stationary.Transform(stationary.springs(x, frame.bonds, contacts, frame.fixed))
        x, trace, accepted = descend(
            engine.compute,
            x,
            frame.fixed,
            change,
            steps=setup["steps"],
            radius=setup["max_step_angstrom"],
        )
        u, f = engine.compute(x)
        middle = dict(**segment.observe(frame, x, f), potential_ev=u)
        print("After descent", middle, flush=True)
        passes = []
        traces = [trace]
        for j in range(4):
            contacts = frame.stiff(x)
            metric = stationary.springs(x, frame.bonds, contacts, frame.fixed)
            result, x, f, trace = stationary.solve(
                engine.compute,
                x,
                frame.fixed,
                stationary.Transform(metric),
                limit=limit if contacts or j else min(300, limit),
                target=recipe["target_ev_a"],
                notify=lambda i, state: print(
                    "Iteration", i, "force norm", round(state[1], 6), flush=True
                ),
            )
            traces.append(trace)
            passes.append(dict(contacts=[list(c) for c in contacts], **result))
            if result["converged"]:
                break
        u, f = engine.compute(x)
        final = dict(**segment.observe(frame, x, f), potential_ev=u)
    if not np.array_equal(x[frame.fixed], frame.xyz[frame.fixed]):
        raise ValueError("Fixed support moved")
    np.savez_compressed(path, positions=x, force=f, mask=frame.fixed, trace=np.vstack(traces))
    report = dict(
        recipe=recipe,
        preparation=setup,
        sha256=digest(path),
        atoms=len(x),
        driver_sites=frame.split,
        fixed=int(frame.fixed.sum()),
        pose=frame.pose.tolist(),
        speed_rad_ps=frame.speed.tolist(),
        initial=initial,
        after=final,
        passes=passes,
        descent=dict(accepted=accepted, evaluations=len(traces[0]), after=middle),
        converged=bool(
            final["force_norm_ev_a"] <= recipe["target_ev_a"] and not final["over_cutoff"]
        ),
    )
    atomic_json(out, report)
    return report
