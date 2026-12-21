"""Run a separate CG refinement of a verified finite-iteration FIRE geometry."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import compliance, refinement
from nanollm.gears.beam import recover
from nanollm.lammps import Simulator


def run(a):
    beam = recover()
    sim = Simulator.local()
    mask = compliance.bushing_mask(beam)
    for label in a.frames:
        if label not in ("original", "cad") and not (len(label) == 3 and label.isdigit()):
            raise ValueError("Unexpected frame code")
        root = a.source / label
        source = root / "result.json"
        meta = json.loads(source.read_bytes())
        cfg = meta["config"]
        if (
            cfg["binary"] != digest(sim.binary)
            or cfg["protocol"] != digest(Path(compliance.__file__))
            or cfg["label"] != label
            or digest(root / "relaxed.npy") != meta["dump_sha256"]
        ):
            raise ValueError("Source or simulator changed")
        output = a.output / label
        output.mkdir(exist_ok=True, parents=True)
        recipe = dict(
            parent=digest(source),
            script=digest(Path(__file__)),
            protocol=digest(Path(refinement.__file__)),
            steps=a.steps,
            target=cfg["tolerance"],
        )
        dest = output / "result.json"
        dump = output / "refined.npy"
        if dest.exists():
            info = json.loads(dest.read_bytes())
            if info["recipe"] != recipe or info["sha256"] != digest(dump):
                raise ValueError("Changed refinement")
            print("Verified", label)
            continue
        print("Refining", label, flush=True)
        stats, coords, log = refinement.refine(
            sim,
            beam,
            np.array(cfg["pose"]),
            mask,
            np.load(root / "relaxed.npy", allow_pickle=False),
            steps=a.steps,
            target=cfg["tolerance"],
        )
        np.save(dump, coords, allow_pickle=False)
        (output / "lammps.log").write_text(log)
        atomic_json(dest, dict(recipe=recipe, sha256=digest(dump), measurements=stats))
        print(
            label,
            stats["reason"],
            stats["iterations"],
            stats["residual_fnorm_ev_a"],
            stats["after"]["reaction_nn"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", nargs="+")
    p.add_argument("--source", type=Path, default=Path(".local/relax-beam"))
    p.add_argument("--output", type=Path, default=Path(".local/refine-beam"))
    p.add_argument("--steps", type=int, default=1800)
    run(p.parse_args())
