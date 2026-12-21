"""Separate close non-parent H–C contacts without deleting sites or editing bonds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from atompile.fetch import atomic_json, digest
from nanollm.lammps import Simulator

from . import descent, segment, stationary


def displace(x, bonds, fixed, contacts, *, target=2.0, steps=12, rings=5):
    """Shortest step in a local bond metric with prescribed linearized gap change."""
    x = np.asarray(x, dtype=np.float64)
    edges = np.asarray(bonds, dtype=np.int64)
    contacts = np.asarray(contacts, dtype=np.int64)
    if (
        contacts.ndim != 2
        or contacts.shape[1] != 2
        or not len(contacts)
        or len(np.unique(np.sort(contacts, axis=1), axis=0)) != len(contacts)
        or np.any(contacts[:, 0] == contacts[:, 1])
        or contacts.min() < 0
        or contacts.max() >= len(x)
        or not 1.8 < target < 2.6
        or not 2 <= rings <= 8
        or not 4 <= steps <= 32
        or not np.isfinite(x).all()
        or np.any(fixed[contacts])
    ):
        raise ValueError("Invalid interfaces")
    frontier = np.zeros(len(x), dtype=bool)
    frontier[contacts] = True
    for _ in range(rings):
        interior = frontier.copy()
        frontier[edges[interior[edges].any(1)]] = True
    keep = np.flatnonzero(frontier)
    mapping = np.full(len(x), -1, dtype=int)
    mapping[keep] = np.arange(len(keep))
    network = mapping[edges[frontier[edges].all(1)]]
    local_frozen = (fixed | ~interior)[keep]
    sites = mapping[contacts]
    mobile = np.repeat(~local_frozen, 3)
    z = x[keep].copy()
    a, b = sites.T
    for remaining in range(steps, 0, -1):
        u = z[a] - z[b]
        gaps = np.linalg.norm(u, axis=1)
        if gaps.min() <= 0.4 or (remaining == steps and gaps.max() >= target):
            raise ValueError("No short contact to open")
        unit = u / gaps[:, None]
        derivative = np.zeros((len(a), len(z), 3))
        derivative[np.arange(len(a)), a] = unit
        derivative[np.arange(len(a)), b] = -unit
        jac = derivative.reshape(len(a), -1)[:, mobile]
        metric = stationary.springs(z, network, network, local_frozen)
        inverse = splu(metric).solve(jac.T)
        shift = inverse @ np.linalg.solve(jac @ inverse, (target - gaps) / remaining)
        z[~local_frozen] += shift.reshape(-1, 3)
    ans = x.copy()
    ans[keep] = z
    if not np.array_equal(ans[fixed], x[fixed]) or not np.isfinite(ans).all():
        raise ValueError("Moved a support or reached an invalid position")
    return ans


def distances(frame, x, contacts):
    i, j = np.asarray(contacts).T
    gap = np.linalg.norm(x[i] - x[j], axis=1)
    u, v = frame.bonds.T
    old = np.linalg.norm(frame.xyz[u] - frame.xyz[v], axis=1)
    now = np.linalg.norm(x[u] - x[v], axis=1)
    light = np.flatnonzero((frame.numbers == 1) & ~frame.bushing)
    core = np.flatnonzero((frame.numbers == 6) & frame.bushing)
    close = cKDTree(x[core]).query(x[light])[0]
    return dict(
        gaps_angstrom=gap.tolist(),
        minimum_rim_h_to_bushing_carbon_angstrom=float(close.min()),
        within_cutoff=int((close < 1.8).sum()),
        maximum_displacement_angstrom=float(np.linalg.norm(x - frame.xyz, axis=1).max()),
        maximum_bond_length_change_angstrom=float(np.max(np.abs(old - now))),
        longest_bond_angstrom=float(now.max()),
        minimum_separation_angstrom=float(cKDTree(x).query(x, k=2)[0][:, 1].min()),
    )


def parameters():
    return dict(
        algorithm="open-interface",
        source=digest(Path(__file__)),
        damped=descent.protocol(),
        settings=dict(target=2.0, steps=12, rings=5),
    )


def nonparent(frame, x):
    h = np.flatnonzero(frame.numbers == 1)
    c = np.flatnonzero(frame.numbers == 6)
    near = cKDTree(x[h]).sparse_distance_matrix(cKDTree(x[c]), 1.8, output_type="dict")
    edges = {tuple(sorted(pair)) for pair in frame.bonds.tolist()}
    return sorted(
        (int(h[i]), int(c[j]))
        for (i, j), sep in near.items()
        if sep < 1.8 and tuple(sorted((h[i], c[j]))) not in edges
    )


def seed(frame):
    contacts = nonparent(frame, frame.xyz)
    refs = sorted([int(frame.source[i]), int(frame.source[j])] for i, j in contacts)
    if len(refs) != 8 or [15558, 5373] not in refs or [15703, 4606] not in refs:
        raise ValueError("Unexpected assembly interface")
    x = displace(frame.xyz, frame.bonds, frame.fixed, contacts, **parameters()["settings"])
    start = distances(frame, x, contacts)
    if (
        nonparent(frame, x)
        or start["maximum_bond_length_change_angstrom"] > 0.1
        or start["minimum_separation_angstrom"] < 0.85
    ):
        raise ValueError(f"Poor initial geometry {start}")
    return x, contacts, refs, start


def prepare(root, start, folder, limit=1000):
    frame = segment.from_pair(root, start)
    sim = Simulator.local()
    setup = parameters()
    recipe = dict(**segment.inputs(root, start, sim), limit=limit)
    out = folder / "relaxed.json"
    path = folder / "relaxed.npz"
    if out.exists():
        report = json.loads(out.read_bytes())
        if (
            report["recipe"] != recipe
            or report["preparation"] != setup
            or digest(path) != report["sha256"]
        ):
            raise ValueError("Different interface experiment")
        return report
    folder.mkdir(parents=True, exist_ok=True)
    x, contacts, refs, opening = seed(frame)
    print("Opened", opening, flush=True)
    opened = x.copy()
    with stationary.forces(sim, frame.parts(x)) as engine:
        u, f = engine.compute(x)
        initial = dict(**segment.observe(frame, x, f), potential_ev=u)

        def transform(x):
            return stationary.Transform(
                stationary.springs(x, frame.bonds, frame.stiff(x), frame.fixed)
            )

        x, trace, accepted = descent.descend(
            engine.compute,
            x,
            frame.fixed,
            transform(x),
            steps=setup["damped"]["steps"],
            radius=setup["damped"]["max_step_angstrom"],
        )
        u, f = engine.compute(x)
        middle = dict(**segment.observe(frame, x, f), potential_ev=u)
        passes = []
        traces = [trace]
        for k in range(4):
            stiff = frame.stiff(x)
            stats, x, f, trace = stationary.solve(
                engine.compute,
                x,
                frame.fixed,
                transform(x),
                limit=limit if k or stiff else min(limit, 300),
                target=recipe["target_ev_a"],
                notify=lambda i, a: print("Iteration", i, "norm", round(a[1], 6), flush=True),
            )
            passes.append(dict(contacts=[list(c) for c in stiff], **stats))
            traces.append(trace)
            if stats["converged"]:
                break
        u, f = engine.compute(x)
        final = dict(**segment.observe(frame, x, f), potential_ev=u)
    if not np.array_equal(frame.xyz[frame.fixed], x[frame.fixed]):
        raise ValueError("Fixed support moved")
    np.savez_compressed(
        path, positions=x, force=f, mask=frame.fixed, trace=np.vstack(traces), opened=opened
    )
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
        passes=passes,
        after=final,
        descent=dict(accepted=accepted, evaluations=len(traces[0]), after=middle),
        separation=dict(
            input_pairs=refs,
            seed=opening,
            final=distances(frame, x, contacts),
            final_contacts=[
                [int(frame.source[i]), int(frame.source[j])] for i, j in nonparent(frame, x)
            ],
        ),
        converged=bool(
            final["force_norm_ev_a"] <= recipe["target_ev_a"] and not final["over_cutoff"]
        ),
    )
    atomic_json(out, report)
    return report
