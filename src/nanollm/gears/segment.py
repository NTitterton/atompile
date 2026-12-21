"""Match rigid and mobile-atom starts with the same rim geometry and remote supports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from atompile.fetch import atomic_json, digest
from nanollm.geometry import Atoms
from nanollm.lammps import POTENTIAL_SHA256, Simulator
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN

from . import anchoring, beam, compliance, panel, stationary
from .parts import Mesh, cad


@dataclass(frozen=True)
class Frame:
    pair: Mesh
    split: int
    xyz: np.ndarray
    numbers: np.ndarray
    bonds: np.ndarray
    mass: np.ndarray
    fixed: np.ndarray
    source: np.ndarray
    pose: np.ndarray
    speed: np.ndarray
    bushing: np.ndarray
    load: float
    pitch: float

    def parts(self, pos):
        return tuple(
            Atoms(self.numbers[s], pos[s]) for s in (slice(self.split), slice(self.split, None))
        )

    def stiff(self, pos):
        """Record extra nonbonded hydrogen-carbon contacts near an interface."""
        edges = beam.undirected(self.bonds)
        light = np.flatnonzero((self.numbers == 1) & ~self.bushing)
        core = np.flatnonzero((self.numbers == 6) & self.bushing)
        near = cKDTree(pos[core]).query_ball_point(pos[light], 1.4)
        return sorted(
            (int(i), int(core[j]))
            for i, js in zip(light, near, strict=True)
            for j in js
            if tuple(sorted((int(i), int(core[j])))) not in edges
        )


def from_pair(root, start):
    """The CAD reindexing uses the same library order across products and edits."""
    report, pair, mount, duty = panel.open_pair(root)
    if report["state"] != "loaded" or (pair.driver.teeth, pair.follower.teeth) != (8, 16):
        raise ValueError("This check needs a seated S8 to S16 pair")
    original = beam.recover()
    is_fixed, _ = anchoring.ends(original)
    bushings = compliance.bushing_mask(original)
    oldsplit = len(original.mesh.driver.atoms)
    n = len(pair.driver.atoms)
    original_z = np.r_[original.mesh.driver.atoms.numbers, original.mesh.follower.atoms.numbers]
    with np.load(root / "geometry.npz", allow_pickle=False) as data:
        ids = data["source_index"].astype(np.int64)
        z = data["atomic_numbers"]
        edges = data["bonds"]
    for rotor, key, s in ((pair.driver, "S8", slice(n)), (pair.follower, "S16", slice(n, None))):
        src = ids[s]
        size = len(cad(key).atoms)
        if (
            rotor.origin not in {cad(key).origin, original.mesh.driver.origin}
            or src.min() < -1
            or src.max() >= size
            or len(set(src[src >= 0])) != np.sum(src >= 0)
        ):
            raise ValueError("Changed source order or invalid cap index")
    ids[n:] += np.where(ids[n:] >= 0, oldsplit, 0)
    keep = ids >= 0
    if not np.array_equal(original_z[ids[keep]], z[keep]):
        raise ValueError("Site mapping changed")
    fixed = keep & is_fixed[ids]
    on = keep & bushings[ids]
    if fixed.sum() != is_fixed.sum() or on.sum() != bushings.sum():
        raise ValueError("An edited rotor changed its mounting sites")
    trace = np.load(root / "motion.npy", allow_pickle=False, mmap_mode="r")
    index = int(np.argmin(abs(trace[:, 0] - start)))
    if not np.isclose(trace[index, 0], start, atol=1e-8, rtol=0):
        raise ValueError("Time outside nominal trajectory")
    pose = np.r_[trace[index, 1:3], mount.span, mount.axial]
    pos = np.vstack([s.xyz for s in pair.place(pose)])
    mass = np.where(z == 6, 12.011, 1.008)
    speed = np.array([np.copysign(pair.driver.period / duty.pitch, duty.load), trace[index, 3]])
    return Frame(pair, n, pos, z, edges, mass, fixed, ids, pose, speed, on, duty.load, duty.pitch)


def observe(frame, pos, force):
    delta = np.linalg.norm(pos[frame.bonds[:, 0]] - pos[frame.bonds[:, 1]], axis=1)
    outer = np.where(frame.numbers[frame.bonds].sum(1) == 12, 2.0, 1.8)
    gap = cKDTree(pos[: frame.split]).query(pos[frame.split :])[0]
    contacts = frame.stiff(pos)
    return dict(
        reaction_nn=float(np.linalg.norm(force[frame.split :].sum(0)) * EV_PER_ANGSTROM_TO_NN),
        force_norm_ev_a=float(np.linalg.norm(force[~frame.fixed])),
        minimum_gap_angstrom=float(gap.min()),
        over_cutoff=int(np.sum(delta >= outer)),
        longest_bond_angstrom=float(delta.max()),
        rms_displacement_angstrom=float(np.sqrt(((pos - frame.xyz) ** 2).sum(1).mean())),
        extra_contacts=[[i, j, float(np.linalg.norm(pos[i] - pos[j]))] for i, j in contacts],
    )


def inputs(root, start, sim):
    return dict(
        source=digest(root / "pair.json"),
        start_ps=start,
        force_field=POTENTIAL_SHA256,
        library=digest(stationary.SHARED),
        executable=digest(sim.binary),
        code=digest(Path(__file__)),
        depends={
            name: digest(Path(__file__).with_name(name + ".py"))
            for name in ("stationary", "anchoring", "beam", "compliance", "panel")
        },
        target_ev_a=0.01,
    )


def prepare(root, start, folder, limit=1000):
    frame = from_pair(root, start)
    sim = Simulator.local()
    recipe = dict(**inputs(root, start, sim), limit=limit)
    out = folder / "relaxed.json"
    path = folder / "relaxed.npz"
    if out.exists():
        item = json.loads(out.read_bytes())
        if item["recipe"] != recipe or item["sha256"] != digest(path):
            raise ValueError("Changed preparation")
        return item
    folder.mkdir(exist_ok=True, parents=True)
    x = frame.xyz.copy()
    with stationary.forces(sim, frame.parts(x)) as engine:
        u, f = engine.compute(x)
        first = observe(frame, x, f)
        first["potential_ev"] = u
        print("Initial", first, flush=True)
        passes = []
        traces = []
        # A close H-C pair can appear only after the first few optimization steps.
        # Adapt the metric to it between passes, leaving the potential untouched.
        for j in range(4):
            contacts = frame.stiff(x)
            print("Pass", j, "stiff contacts", len(contacts), flush=True)
            metric = stationary.springs(x, frame.bonds, contacts, frame.fixed)
            transform = stationary.Transform(metric)

            def notify(i, state):
                print(
                    "Iteration",
                    i,
                    "energy",
                    round(state[0], 6),
                    "force norm",
                    round(state[1], 6),
                    flush=True,
                )

            result, x, f, trace = stationary.solve(
                engine.compute,
                x,
                frame.fixed,
                transform,
                limit=limit if contacts or j > 0 else min(300, limit),
                target=recipe["target_ev_a"],
                notify=notify,
            )
            traces.append(trace)
            passes.append(dict(contacts=[list(c) for c in contacts], **result))
            if result["converged"]:
                break
        u, f = engine.compute(x)
        final = observe(frame, x, f)
        final["potential_ev"] = u
    if not np.array_equal(x[frame.fixed], frame.xyz[frame.fixed]):
        raise ValueError("A fixed support moved")
    np.savez_compressed(path, positions=x, force=f, mask=frame.fixed, trace=np.vstack(traces))
    report = dict(
        recipe=recipe,
        sha256=digest(path),
        atoms=len(x),
        driver_sites=frame.split,
        fixed=int(frame.fixed.sum()),
        pose=frame.pose.tolist(),
        speed_rad_ps=frame.speed.tolist(),
        initial=first,
        after=final,
        passes=passes,
        converged=final["force_norm_ev_a"] <= recipe["target_ev_a"] and not final["over_cutoff"],
    )
    atomic_json(out, report)
    return report
