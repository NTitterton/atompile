"""Evaluate compliance of the assembled gear pair at a measured contact extreme."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import compliance
from nanollm.gears.beam import recover
from nanollm.lammps import Simulator
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM


def main(args):
    beam = recover()
    sim = Simulator.local()
    clamps = compliance.bushing_mask(beam)
    for label in args.frames:
        if label == "cad":
            pose = beam.pose()
            parent = beam.report["source_sha256"]
        else:
            if (len(label) != 3 or not label.isdigit()) and label != "original":
                raise ValueError("Expected a design program, original, or cad")
            source = args.traces / label / "nominal.npy"
            meta = json.loads(source.with_suffix(".json").read_bytes())
            parent = digest(source)
            if (
                parent != meta["trace_sha256"]
                or meta["input_sha256"] != beam.report["source_sha256"]
            ):
                raise ValueError("Changed beam trajectory")
            series = np.load(source, allow_pickle=False)
            peak = int(series[:, 9].argmax())
            axes = meta["axes"]
            pose = np.array([*series[peak, 1:3], axes["span"], axes["axial"]])
        first = beam.mesh.contacts(pose)
        config = dict(
            label=label,
            source=parent,
            pose=pose.tolist(),
            limit=args.maxiter,
            tolerance=args.tolerance,
            protocol=digest(Path(compliance.__file__)),
            runner=digest(Path(__file__)),
            binary=digest(sim.binary),
        )
        target = args.dest / label
        target.mkdir(exist_ok=True, parents=True)
        result = target / "result.json"
        if result.exists():
            old = json.loads(result.read_bytes())
            if old["config"] != config or digest(target / "relaxed.npy") != old["dump_sha256"]:
                raise ValueError("Changed relaxation experiment")
            print("Verified", label)
            continue
        print("Relaxing", label, "mobile", int((~clamps).sum()), flush=True)
        record, dump, log = compliance.relax(
            sim, beam, pose, clamps, maxiter=args.maxiter, tolerance=args.tolerance
        )
        np.save(target / "relaxed.npy", dump, allow_pickle=False)
        (target / "lammps.log").write_text(log)
        info = dict(
            config=config,
            dump_sha256=digest(target / "relaxed.npy"),
            screened_reaction_nn=float(np.linalg.norm(first[1:4]) * EV_PER_ANGSTROM_TO_NN),
            screened_torque_pn_nm=float(first[5] * EV_TO_PN_NM),
            minimization=record,
        )
        atomic_json(result, info)
        print(
            label,
            record["reason"],
            record["iterations"],
            record["residual_fnorm_ev_a"],
            "reaction nN",
            record["before"]["reaction_nn"],
            "to",
            record["after"]["reaction_nn"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", nargs="+")
    p.add_argument("--traces", type=Path, default=Path(".local/beam"))
    p.add_argument("--dest", type=Path, default=Path(".local/relax-beam"))
    p.add_argument("--maxiter", type=int, default=2000)
    p.add_argument("--tolerance", type=float, default=0.01)
    main(p.parse_args())
