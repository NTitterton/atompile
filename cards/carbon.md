# AtomPile Carbon

Atomic positions and site forces for elemental carbon and hydrocarbons. Each structure contains carbon, may contain hydrogen and has no other elements. This subset of AtomPile covers the elements in its gears and nanotube bearings. These are calculations from the source collections. They do not establish the accuracy of a model on an assembled machine.

## Read a structure

```python
from datasets import load_dataset
import numpy as np

data = load_dataset("./carbon", name="carbon_forces", split="train", streaming=True)
row = next(iter(data))
z = np.asarray(row["atomic_numbers"])
r = np.asarray(row["positions_angstrom"])
f = np.asarray(row["forces_ev_a"])
assert r.shape == f.shape == (len(z), 3)
print(row["source"], row["method"], row["formula"])
print(np.linalg.norm(f, axis=1).max())
```

Use `source` and `method` to choose compatible calculations before fitting. Some sources contain energies with different offsets or reference systems. Spin, charge and other electronic conditions may be incompletely specified. Identical coordinates can carry different labels. Use the original collection to resolve ambiguities.

With the nanoLLM reader's `ase` extra installed, load verified local files as [ASE structures](https://docs.ase-lib.org/ase/atoms.html). The calculator holds the recorded labels at that geometry. Original stress, charge and mobility fields remain in the source table.

```python
from atompile.ase import iter_atoms
from atompile.snapshot import Snapshot

batches = Snapshot("./carbon").batches("carbon_forces", "train", take=1)
atoms = next(iter_atoms(batches))
print(atoms.info["method"], atoms.get_forces()[0], atoms.calc.results.get("energy"))
```

## What a row means

- `n_atoms` and `n_carbon` count all sites and carbon sites. The remaining sites are hydrogen. `positions_angstrom` and `cell_angstrom` use Å, `pbc` contains three periodic flags and `energy_ev` uses eV when supplied. There is no energy imputation.
- `forces_ev_a` stores eV/Å in site order. `max_force_ev_a` is the maximum Euclidean norm across sites. A missing `movable` mask does not guarantee that all atoms could move. Keep `stress_native` with its source convention. Charges, site tags and movement constraints are source dependent.
- `force_norm_ev_a` is the norm over all force components. `net_force_ev_a` is the norm of the vector sum. In nonperiodic systems, `torque_ev` is the norm of the summed moments about the unweighted centroid. `relative_torque_a` divides this by the force norm and is zero for zero force. `large_residual` flags torque above 0.05 eV and relative torque above 0.1 Å together. These last three fields are null for periodic frames. Constraints, fields, precision or site mismatches can affect residuals. No example was removed by these thresholds.
- `force_origin=frame` uses the normalized source vectors. For `ani2x`, `force_origin=ani_reference` uses vectors from the original ANI-2x archive mapped to the stored sites by element and position. `force_discrepancy` records if the maximum change exceeded 0.0001 eV/Å. It is null outside that comparison. The original positions and energies stay in place.

## Splits and duplicates

Every row in a reduced composition group stays in one of `train`, `validation` and `test`. The `audit` split comes from separately reserved collections. It can contain the same compositions as the other splits. The split field overrides the nominal `composition_split` for these rows. No pooled structure with an exact audit geometry enters the other splits. Keep audit measurements for independent diagnostics.

The geometry key uses site order, binary32 positions and cell, species and periodicity. A permutation, translation or rotation can change it. Keep related trajectories together. Repeated calculations are preserved. `copies`, `first` and `first_within_source` describe the **full** parent before the force filter. A first occurrence might lack forces. Group by `geometry_sha256` within the chosen calculation family for deduplication.

### Reserved trajectories

For a complete v1 build, [the time map](provenance/md22_sequence.parquet) gives the numerical MD22 frame index for every audit structure. Join by `lock_id` and `frame_row`. Within a source, sort by `frame` before computing displacements. The original `source_row` is storage order. Successive entries there may be separated by thousands of simulation frames. For each neighboring pair in time, `estimated_delta_ev` is the negative dot product of mean endpoint forces with displacements summed over all sites. The last frame has null next-step values.

## Sources

The AtomPile parent manifest has SHA-256 `{{PARENT}}`. Use `source` to look up authors, method context, licenses and versions in the [catalog](provenance/catalog.json). The [lock](provenance/objects.csv) and [selection](provenance/selection.json) cover the wider collection. `lock_id` and `frame_row` address the parent frame. `object`, `source_row` and the configuration fields retain source identifiers. The [edition receipt](provenance/edition.json) reports counts by split, group and source.

For the independent force mapping, credit K. Huddleston, R. Zubatyuk, J. Smith, A. Roitberg, O. Isayev, I. Pickering, C. Devereux and K. Barros, [ANI-2x Release](https://doi.org/10.5281/zenodo.10108942), 2023, CC BY 4.0. See the [alignment receipt](provenance/ani_reference.json) and [parent diagnostics](provenance/force_diagnostics.json) for the complete audit. Retain upstream credits and review the source terms before redistribution.

## Configurations

{{COUNTS}}
