"""Re-evaluate every exported bevel force component with an independent LAMMPS build."""

import argparse
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.snapshot import Snapshot
from nanollm.bevel import elastic, relaxed
from nanollm.gears import stationary
from nanollm.lammps import POTENTIAL_SHA256, Simulator


def check(snapshot, pin):
    verify(snapshot, sha256=pin)
    db = Snapshot(snapshot, sha256=pin)
    sites = pa.Table.from_batches(list(db.batches("sites", "test")))
    if not sites.equals(relaxed.reference()[0]):
        raise ValueError("Unexpected atomic order or element types")
    sim = Simulator.local()
    counts = Counter()
    seen = set()
    worst_f = worst_e = -1.0
    f_id = e_id = None
    for i, s in enumerate(relaxed.frames(db)):
        key = s.info["state_id"]
        if key in seen:
            raise ValueError("Repeated structure in force audit")
        seen.add(key)
        if s.forces is None:
            counts["no_force"] += 1
            continue
        energy, forces = elastic.reload(sim, s.positions, 20250722)
        counts[s.info["support"]] += 1
        de = abs(energy - s.info["energy_ev"])
        df = float(np.max(np.abs(forces - s.forces)))
        if not np.isfinite(de + df) or de > 2e-6 or df > 2e-6:
            raise ValueError(f"Independent force check failed on {key}: {de} eV, {df} eV/Å")
        if de > worst_e:
            worst_e, e_id = de, key
        if df > worst_f:
            worst_f, f_id = df, key
        if (i + 1) % 50 == 0:
            print(i + 1, "states", worst_e, worst_f, flush=True)
    if len(seen) != db.counts["states"]["test"] or f_id is None:
        raise ValueError("Incomplete force audit")
    return dict(
        dataset=pin,
        check=digest(Path(__file__)),
        machine=platform.machine(),
        system=platform.system(),
        library=digest(stationary.SHARED),
        potential=POTENTIAL_SHA256,
        lammps=20250722,
        states=len(seen),
        counts=dict(counts),
        components=(len(seen) - counts["no_force"]) * relaxed.N * 3,
        max_energy_ev=worst_e,
        energy_state=e_id,
        max_force_ev_a=worst_f,
        force_state=f_id,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    report = check(a.snapshot, a.sha256)
    if a.out:
        if not a.out.exists():
            atomic_json(a.out, report)
        if json.loads(a.out.read_bytes()) != report:
            raise ValueError("Different force audit. Choose a new report for another build.")
    print(report)
