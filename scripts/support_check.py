"""Repeat the matched FIRE/CG test after freeing the inner parts of the four bushings."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import anchoring, compliance, refinement
from nanollm.gears.beam import recover
from nanollm.lammps import Simulator


def experiment(args):
    beam = recover()
    mask, counts = anchoring.ends(beam)
    sim = Simulator.local()
    for label in args.frames:
        if label not in ("original", "cad") and not (len(label) == 3 and label.isdigit()):
            raise ValueError("Invalid label")
        src = args.root / label / "result.json"
        orig = json.loads(src.read_bytes())
        cfg = orig["config"]
        if (
            cfg["binary"] != digest(sim.binary)
            or cfg["label"] != label
            or cfg["protocol"] != digest(Path(compliance.__file__))
            or digest(src.parent / "relaxed.npy") != orig["dump_sha256"]
        ):
            raise ValueError("Modified reference")
        pose = np.asarray(cfg["pose"])
        xyz = np.vstack([a.xyz for a in beam.mesh.place(pose)])
        recipe = dict(
            source=digest(src),
            runner=digest(Path(__file__)),
            mask=digest(Path(anchoring.__file__)),
            cg=digest(Path(refinement.__file__)),
            thickness=4,
            counts=counts,
            cg_steps=1800,
        )
        dest = args.dest / label
        dest.mkdir(parents=True, exist_ok=True)
        previous = None
        for stage in ("fire", "cg"):
            output = dest / (stage + ".json")
            dump = dest / (stage + ".npy")
            if output.exists():
                saved = json.loads(output.read_bytes())
                if saved["recipe"] != recipe or saved["dump"] != digest(dump):
                    raise ValueError("Changed relaxation")
                previous = np.load(dump, allow_pickle=False)
                continue
            print(stage, label, counts, flush=True)
            if stage == "fire":
                stats, after, log = compliance.relax(
                    sim, beam, pose, mask, maxiter=cfg["limit"], tolerance=cfg["tolerance"]
                )
            else:
                stats, after, log = refinement.refine(
                    sim,
                    beam,
                    pose,
                    mask,
                    previous,
                    steps=recipe["cg_steps"],
                    target=cfg["tolerance"],
                )
            np.save(dump, after, allow_pickle=False)
            (dest / (stage + ".log")).write_text(log)
            atomic_json(
                output,
                dict(
                    recipe=recipe,
                    dump=digest(dump),
                    stats=stats,
                    displacements=anchoring.block_motion(beam, xyz, after[:, 2:5]),
                    initial=anchoring.contacts(beam, xyz),
                    terminal=anchoring.contacts(beam, after[:, 2:5]),
                ),
            )
            previous = after
            print(
                label,
                stage,
                stats["reason"],
                stats["residual_fnorm_ev_a"],
                stats["after"]["reaction_nn"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", nargs="+")
    p.add_argument("--root", type=Path, default=Path(".local/relax-beam"))
    p.add_argument("--dest", type=Path, default=Path(".local/ends"))
    experiment(p.parse_args())
