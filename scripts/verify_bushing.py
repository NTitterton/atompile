"""Compare AIREBO energy derivatives and projected forces for two short H–C contacts."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import anchoring, beam, force_probe
from nanollm.lammps import POTENTIAL_SHA256, Simulator


def run(args):
    assembly = beam.recover()
    sim = Simulator.local()
    split = len(assembly.driver_ids)
    result = {}
    for label in args.poses:
        path = args.root / label / "result.json"
        record = json.loads(path.read_bytes())
        dump = path.parent / "refined.npy"
        if digest(dump) != record["sha256"]:
            raise ValueError("Wrong saved frame")
        frame = np.load(dump, allow_pickle=False)
        contacts = anchoring.contacts(assembly, frame[:, 2:5])
        selected = [x for x in contacts if x["distance"] < 1.4]
        if not selected:
            raise ValueError("No short contacts")
        checks = []
        for contact in selected:
            row = force_probe.measure(sim, frame, split, contact["h_id"], contact["c_id"])
            checks.append(row)
            for key in ("as_found", "at_switch"):
                entry = row[key]
                last = entry["checks"][-1]
                print(
                    label,
                    contact["h_id"],
                    key,
                    entry["distance_angstrom"],
                    entry["force_ev_a"],
                    last["force_error_ev_a"],
                    flush=True,
                )
        result[label] = dict(input_sha256=digest(path), contacts=checks)
    atomic_json(
        args.report,
        dict(
            force_field="AIREBO",
            sha256=POTENTIAL_SHA256,
            binary=digest(sim.binary),
            protocol=digest(Path(force_probe.__file__)),
            frames=result,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", nargs="+", choices=["cad", "original", "220", "440"])
    parser.add_argument("--root", type=Path, default=Path(".local/refine-beam"))
    parser.add_argument("--report", type=Path, default=Path("reports/bushing-derivatives.json"))
    run(parser.parse_args())
