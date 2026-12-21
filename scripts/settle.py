"""Follow finite CG relaxations with a graph-preconditioned static minimization."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import anchoring, beam, compliance, refinement, stationary
from nanollm.geometry import Atoms
from nanollm.lammps import POTENTIAL_SHA256, Simulator, initialization, tables, write_data


def independent(sim, parts):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_data(root, parts)
        data = sim.run(
            root,
            initialization(len(parts[0]))
            + """
thermo 1
thermo_style custom step pe
thermo_modify norm no format float %.16g
run 0
write_dump all custom verify.dump id type x y z fx fy fz modify sort id format float %.16g
""",
        )
        out = np.loadtxt(root / "verify.dump", skiprows=9)
        return tables(data)[0][0, 1], out


def run(args):
    system = beam.recover()
    sim = Simulator.local()
    n = len(system.driver_ids)
    bonds = np.vstack((system.mesh.driver.bonds, n + system.mesh.follower.bonds))
    mask = compliance.bushing_mask(system) if args.support == "whole" else anchoring.ends(system)[0]
    for label in args.poses:
        src = args.base / label / "result.json"
        record = json.loads(src.read_bytes())
        reference = record["config"]
        if reference["binary"] != digest(sim.binary) or reference["label"] != label:
            raise ValueError("Inconsistent reference")
        target = reference["tolerance"]
        if args.support == "whole":
            previous = args.cg / label / "result.json"
            root = json.loads(previous.read_bytes())
            frame = previous.parent / "refined.npy"
            if root["recipe"]["parent"] != digest(src) or root["sha256"] != digest(frame):
                raise ValueError("Wrong full-mask restart")
            results = root["measurements"]
        else:
            previous = args.ends / label / "cg.json"
            root = json.loads(previous.read_bytes())
            frame = previous.with_suffix(".npy")
            if root["recipe"]["source"] != digest(src) or root["dump"] != digest(frame):
                raise ValueError("Wrong end-mask restart")
            results = root["stats"]
        dest = args.dest / args.support / label
        dest.mkdir(exist_ok=True, parents=True)
        out = dest / "result.json"
        dump = dest / "frame.npy"
        trace = dest / "trace.npy"
        config = dict(
            source=digest(previous),
            protocol=digest(Path(stationary.__file__)),
            script=digest(Path(__file__)),
            shared=digest(args.library),
            reference=digest(sim.binary),
            force_field=POTENTIAL_SHA256,
            label=label,
            support=args.support,
            limit=args.limit,
            target=target,
        )
        if out.exists():
            saved = json.loads(out.read_bytes())
            if (
                saved["config"] != config
                or digest(dump) != saved["dump"]
                or digest(trace) != saved["trace"]
            ):
                raise ValueError("Modified final run")
            print("Verified", label)
            continue
        pose = np.asarray(reference["pose"])
        parts = system.mesh.place(pose)
        initial = np.vstack([p.xyz for p in parts])
        types = np.concatenate([p.numbers for p in parts])
        original = np.load(frame, allow_pickle=False)
        compliance.observe(original, types, n, pose[2])
        x = original[:, 2:5].copy()
        if np.max(np.abs(initial[mask] - x[mask])) > 1e-8:
            raise ValueError("Inconsistent clamps")

        def pair(coords, types=types):
            return tuple(Atoms(types[s], coords[s]) for s in (slice(n), slice(n, None)))

        tight = [
            (r["h_id"] - 1, r["c_id"] - 1)
            for r in anchoring.contacts(system, x)
            if r["distance"] < 1.4
        ]
        metric = stationary.springs(x, bonds, tight, mask)
        change = stationary.Transform(metric)

        def update(j, state, label=label):
            print(
                label,
                j,
                "potential",
                round(state[0], 7),
                "force norm",
                round(state[1], 6),
                flush=True,
            )

        with stationary.forces(sim, pair(x), args.library) as engine:
            _, f = engine.compute(x)
            start_error = float(np.max(np.abs(f - original[:, 5:])))
            if start_error > 1e-5:
                raise ValueError(f"Inconsistent restart forces by {start_error}")
            final, pos, forces, history = stationary.solve(
                engine.compute, x, mask, change, limit=args.limit, target=target, notify=update
            )
            version = engine.version
        if not np.isclose(
            results["residual_fnorm_ev_a"], final["initial_norm_ev_a"], rtol=2e-5, atol=1e-6
        ):
            raise ValueError("Input force norm mismatch")
        energy, after = independent(sim, pair(pos))
        prop = compliance.observe(after, types, n, pose[2])
        final_error = float(np.max(np.abs(after[:, 5:] - forces)))
        if (
            np.max(np.abs(after[:, 2:5] - pos)) > 1e-8
            or final_error > 1e-5
            or abs(energy - history[:, 0].min()) > 1e-6
            or not np.isclose(
                np.linalg.norm(after[~mask, 5:]), final["residual_fnorm_ev_a"], atol=1e-6
            )
        ):
            raise ValueError("Fresh process disagrees with terminal force calculation")
        np.save(dump, after, allow_pickle=False)
        np.save(trace, history, allow_pickle=False)
        atomic_json(
            out,
            dict(
                config=config,
                library_version=version,
                measurements=final,
                after=prop | refinement.tail_forces(after, mask, n),
                initial_error_ev_a=start_error,
                final_error_ev_a=final_error,
                contacts=anchoring.contacts(system, pos),
                motion=anchoring.block_motion(system, initial, pos),
                dump=digest(dump),
                trace=digest(trace),
            ),
        )
        print(label, final, prop["reaction_nn"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("support", choices=("whole", "ends"))
    p.add_argument("poses", nargs="+", choices=("cad", "original", "220", "440"))
    p.add_argument("--limit", type=int, default=1800)
    p.add_argument("--library", type=Path, default=stationary.SHARED)
    p.add_argument("--base", type=Path, default=Path(".local/relax-beam"))
    p.add_argument("--cg", type=Path, default=Path(".local/refine-beam"))
    p.add_argument("--ends", type=Path, default=Path(".local/ends"))
    p.add_argument("--dest", type=Path, default=Path(".local/settle"))
    run(p.parse_args())
