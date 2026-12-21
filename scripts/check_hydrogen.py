"""Rebuild the matched H neighborhoods with ASE and differentiate their displacement energies."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import hydrogen_basis as basis
import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot
from nanollm import hydrogen as h

EPS = 1.0e-6


def check(snapshot, fn):
    covered = defaultdict(list)
    for batch in snapshot.batches("sites", "train"):
        for r in batch.to_pylist():
            covered[r["carbon_row"]].append(r)
    counts = Counter()
    residual = defaultdict(float)
    for batch in snapshot.batches("frames", "train"):
        block = basis.coverage.arrays(batch)
        matrix = basis.design(fn, *block)
        offset = 0
        for row in batch.to_pylist():
            z = np.array(row["atomic_numbers"])
            sites = np.flatnonzero(z == 1)
            atoms = Atoms(
                numbers=z,
                positions=row["positions_angstrom"],
                cell=row["cell_angstrom"] or None,
                pbc=row["pbc"],
            )
            i, j, dr = neighbor_list("ijD", atoms, 4.0, self_interaction=False)
            for record in covered.pop(row["carbon_row"]):
                center = record["hydrogen"]
                if (
                    z[center] != 1
                    or row["geometry_sha256"] != record["geometry_sha256"]
                    or not np.allclose(
                        record["force_ev_a"], row["forces_ev_a"][center], atol=1.0e-6
                    )
                ):
                    raise ValueError("Central hydrogen mismatch")
                hit = i == center
                expanded = np.r_[1, z[j[hit]]]
                local = np.vstack([np.zeros(3), dr[hit]])
                target = matrix[offset + int(np.searchsorted(sites, center))]
                ref = h.features(expanded, local, 0)[1]
                err = float(np.max(abs(ref - target)))
                if err > 5.0e-10:
                    raise ValueError("Periodic neighbor search or angular derivative disagrees")
                residual["basis"] = max(residual["basis"], err)
                for k in range(3):
                    local[0, k] = -EPS
                    left = h.features(expanded, local, 0)[0]
                    local[0, k] = EPS
                    right = h.features(expanded, local, 0)[0]
                    local[0, k] = 0
                    e = float(np.max(np.abs((left - right) / (2 * EPS) - target[k])))
                    if e > 1.0e-6:
                        raise ValueError("Frozen-environment energy difference disagrees")
                    residual["finite_difference"] = max(residual["finite_difference"], e)
                counts["periodic" if any(row["pbc"]) else "isolated"] += 1
                counts[record["preparation"]] += 1
                counts["sites"] += 1
            offset += len(sites)
        if offset != len(matrix):
            raise ValueError("Missing center")
        print(counts["sites"], "sites", max(residual.values()), flush=True)
    if covered or counts["sites"] != 2446 or counts["damped"] != 57:
        raise ValueError("Wrong contact panel")
    return dict(
        source=snapshot.sha256,
        identity=basis.identity(),
        coefficient_count=h.WIDTH,
        step_angstrom=EPS,
        counts=dict(counts),
        maximum=dict(residual),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contacts", type=Path, default=basis.CONTACTS)
    p.add_argument("--out", type=Path, default=Path("reports/hydrogen-basis.json"))
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.contacts.resolve()):
        p.error("Keep the checks outside the snapshot")
    with basis.kernel() as kernel:
        result = check(Snapshot(a.contacts, sha256=basis.settings()["contacts"]), kernel)
    atomic_json(a.out, result)
    print(result["counts"], result["maximum"])
