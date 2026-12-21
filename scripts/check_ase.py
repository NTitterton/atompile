"""Round-trip examples from every AtomPile Carbon source through ASE trajectory files."""

import argparse
import tempfile
from collections import Counter
from pathlib import Path

import ase
import numpy as np
import pyarrow as pa
from ase.io.trajectory import Trajectory

from atompile import carbon
from atompile.ase import INFO, iter_atoms
from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot


def examples(book, split):
    """First example per source, boundary flags, energy availability and label checks."""
    seen = set()
    for batch in book.batches(carbon.NAME, split, batch_size=2048):
        if not batch.schema.equals(carbon.SCHEMA):
            raise ValueError("Expected a carbon_forces table")
        keep = []
        for i, (source, flags, energy, change, residual) in enumerate(
            zip(
                batch["source"].to_pylist(),
                batch["pbc"].to_pylist(),
                batch["energy_ev"].is_valid().to_pylist(),
                batch["force_discrepancy"].to_pylist(),
                batch["large_residual"].to_pylist(),
                strict=True,
            )
        ):
            key = (source, tuple(flags), energy, change, residual)
            if key not in seen:
                keep.append(i)
                seen.add(key)
        if keep:
            yield batch.take(pa.array(keep))


def check(book):
    sources = set()
    totals = Counter()
    counts = {}
    with tempfile.TemporaryDirectory() as tmp:
        for split in carbon.SPLITS:
            batches = list(examples(book, split))
            if not batches:
                raise ValueError(f"Empty split {split}")
            file = Path(tmp) / f"{split}.traj"
            with Trajectory(file, "w") as output:
                for atoms in iter_atoms(batches):
                    output.write(atoms)
            counts[split] = sum(map(len, batches))
            rows = (row for batch in batches for row in batch.to_pylist())
            with Trajectory(file, "r") as data:
                for atoms, row in zip(data, rows, strict=True):
                    info = {k: row[k] for k in INFO if row.get(k) is not None}
                    if atoms.info != dict(info, split=split) or row["split"] != split:
                        raise ValueError("Changed provenance")
                    np.testing.assert_array_equal(atoms.numbers, row["atomic_numbers"])
                    np.testing.assert_array_equal(atoms.positions, row["positions_angstrom"])
                    np.testing.assert_array_equal(atoms.cell, row["cell_angstrom"])
                    np.testing.assert_array_equal(atoms.pbc, row["pbc"])
                    np.testing.assert_array_equal(atoms.get_forces(), row["forces_ev_a"])
                    energy = row["energy_ev"]
                    if (energy is None and "energy" in atoms.calc.results) or (
                        energy is not None and atoms.get_potential_energy() != energy
                    ):
                        raise ValueError("Changed or invented energy")
                    sources.add(row["source"])
                    totals.update(
                        sites=len(atoms),
                        energies=int(energy is not None),
                        changed_ani=int(row["force_discrepancy"] is True),
                        periodic=int(any(atoms.pbc)),
                        flagged_residual=int(row["large_residual"] is True),
                    )
    return dict(
        manifest=book.sha256,
        ase=ase.__version__,
        sources=sorted(sources),
        examples=counts,
        **totals,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report and args.report.resolve().is_relative_to(args.snapshot.resolve()):
        p.error("Keep reports outside the dataset")
    report = check(Snapshot(args.snapshot, sha256=args.sha256))
    if args.report:
        atomic_json(args.report, report)
    print(len(report["sources"]), "sources", report["examples"], report["sites"], "sites")
