"""Convert the aligned frame stream or carbon edition to ASE single-point observations."""

from __future__ import annotations

import numpy as np

from . import force_policy, index, stream

INFO = (
    "source",
    "object",
    "source_row",
    "lock_id",
    "frame_row",
    "geometry_sha256",
    "group",
    "method",
    "software",
    "series",
    "step",
    "force_origin",
    "force_discrepancy",
    "large_residual",
)


def _checked(batch):
    """Require the aligned view. Raw frame files can contain reordered force labels."""
    if not batch.select(stream.SCHEMA.names).schema.equals(stream.SCHEMA):
        raise ValueError("Unexpected frame types")
    keys, groups, splits, _ = index.batch_keys(batch)
    if (
        not index.hex_column(keys).equals(batch["geometry_sha256"])
        or groups != batch["group"].to_pylist()
        or splits != batch["composition_split"].to_pylist()
        or batch["in_audit"].null_count
    ):
        raise ValueError("Changed coordinates or composition split")
    for row in batch.to_pylist():
        split = "audit" if row["in_audit"] else row["composition_split"]
        if row.get("split", split) != split:
            raise ValueError("Different physical split")
        labels = {}
        if row["energy_ev"] is not None:
            if not np.isfinite(row["energy_ev"]):
                raise ValueError("Invalid energy")
            labels["energy"] = row["energy_ev"]
        aligned = not force_policy.trusted(row["source"])
        forces = row["forces_ev_a"]
        origin = None
        if forces:
            forces = np.asarray(forces, dtype=float)
            if forces.shape != (row["n_atoms"], 3) or not np.isfinite(forces).all():
                raise ValueError("Invalid site forces")
            labels["forces"] = forces
            origin = "ani_reference" if aligned else "frame"
        if (
            not row["source"]
            or (aligned and "forces" not in labels)
            or (row["force_discrepancy"] is not None) != aligned
            or row["force_origin"] != origin
        ):
            raise ValueError("Missing or inconsistent force provenance")
        yield row, split, labels


def iter_atoms(batches):
    """Yield ASE Atoms with stored energies (eV) and forces (eV/Å) where available.

    Pass complete Arrow batches from frame_batches or the carbon_forces table.
    No cell wrapping, site constraints, charge assignment or stress conversion is done.
    """
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    for batch in batches:
        if not set(stream.SCHEMA.names).issubset(batch.schema.names):
            raise ValueError("Use frame_batches or complete carbon_forces records")
        if not len(batch):
            continue
        for row, split, labels in _checked(batch):
            info = {k: row[k] for k in INFO if row.get(k) is not None}
            atoms = Atoms(
                numbers=row["atomic_numbers"],
                positions=row["positions_angstrom"],
                cell=row["cell_angstrom"],
                pbc=row["pbc"],
                info=dict(info, split=split),
            )
            if labels:
                atoms.calc = SinglePointCalculator(atoms, **labels)
            yield atoms
