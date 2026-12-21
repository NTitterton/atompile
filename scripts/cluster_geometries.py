"""Prepare two bushing contacts at three independently capped sizes."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import fragments, segment, stationary
from nanollm.geometry import Atoms
from nanollm.lammps import POTENTIAL_SHA256, Simulator


def main(args):
    parent = args.source / "trim_league_uncut"
    frame = segment.from_pair(parent, 691)
    sim = Simulator.local()
    if not np.array_equal(frame.source, np.arange(len(frame.xyz))):
        raise ValueError("Expected intact atom order")
    rows = {}
    for label, folder in (("damped", "impact-staged"), ("opened", "impact-open")):
        sub = args.runs / folder / parent.name
        receipt = sub / "relaxed.json"
        binary = sub / "relaxed.npz"
        doc = json.loads(receipt.read_bytes())
        if (
            not doc["converged"]
            or doc["recipe"]["source"] != digest(parent / "pair.json")
            or doc["recipe"]["force_field"] != POTENTIAL_SHA256
            or digest(binary) != doc["sha256"]
            or doc["recipe"]["start_ps"] != 691
        ):
            raise ValueError("Unverified preparation")
        with np.load(binary, allow_pickle=False) as data:
            pos = data["positions"]
            force = data["force"]
        for name, center in fragments.CONTACTS.items():
            for depth in (1, 2, 3):
                tag = f"{name}-{depth}-{label}"
                t = fragments.topology(frame.numbers, frame.bonds, name, depth)
                z = np.asarray(t["numbers"])
                x = fragments.coords(t, pos)
                h = t["center"][0]
                # Both groups interact identically under this nonperiodic AIREBO template.
                n = len(t["source"])
                parts = (Atoms(z[:n], x[:n]), Atoms(z[n:], x[n:]))
                with stationary.forces(sim, parts) as eng:
                    e, f = eng.compute(x)
                item = dict(
                    topology=t,
                    preparation=label,
                    source_sha256=digest(receipt),
                    coordinates_angstrom=x.tolist(),
                    full_h_ev_a=force[center[0]].tolist(),
                    airebo_ev=e,
                    airebo_forces_ev_a=f.tolist(),
                )
                target = args.dest / (tag + ".json")
                atomic_json(target, item)
                rows[tag] = digest(target)
                print(
                    tag,
                    t["formula"],
                    len(t["caps"]),
                    round(float(f[h] @ fragments.outward(x, t)), 5),
                    flush=True,
                )
    atomic_json(
        args.dest / "index.json",
        dict(
            version="capped-v1",
            source=digest(parent / "pair.json"),
            code=digest(Path(fragments.__file__)),
            builder=digest(Path(__file__)),
            method=POTENTIAL_SHA256,
            library=digest(stationary.SHARED),
            files=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/examples/tooth"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--dest", type=Path, default=Path("runs/electrons/inputs"))
    main(p.parse_args())
