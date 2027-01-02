# Held Shapes

How much does the input torque change when a gear can bend? Start with the [nominal and relaxed comparison](flexible-finals.md). These are independent stationary solves at zero temperature. A row represents the two gears at one input angle under one signed load.

[Download Held Shapes](https://huggingface.co/datasets/nicktitterton/atompile/tree/held-shapes) for the signed measurements and new endpoints. The verified manifest SHA-256 is [`75c52f848b295c2a92479a4174ea517906f1f18550aa65082af2c03de5d13f60`](https://huggingface.co/datasets/nicktitterton/atompile/blob/5d754b4afdc27830ca654556b366a965b8b985db/manifest.json).

## Read a loaded gear

For the paired comparison only, download two small tables. They contain outcomes. Reserve the entire family of related wheels for the same side of any future train and test split.

```sh
python scripts/download_tables.py held-shapes --table task signed --table measurements signed --limit-mb 10
```

```python
from atompile import held_shapes as held

db = held.evidence()
report = held.grade(db)
model = report["results"]["roles"]["learned"]
same = report["results"]["matched"][model]["overall"]
print(same["matched"], same["gained"], same["lost"])
for level in ("rigid", "relaxed"):
    pair = same[level]
    if pair is not None:
        print(level, pair["change_pN_nm"])
```

The signed change is the candidate’s RMS input torque error minus Uniform’s on the exact same usable poses. Negative values favor the candidate on this measure. Report losses separately. The primary comparison requires retention of every usable Uniform pose with observations of both signs. All drawings face 64 requests. Each pair of drawings can have its own subset in common.

The full archive adds coordinates, forces, bonds and anchor indices. The optional ASE extra exposes one recorded configuration and its single-point energy and forces.

```sh
python scripts/download_experiments.py held-shapes
```

```python
from atompile import held_shapes as held

db = held.evidence("artifacts/experiments/held-shapes")
row = next(r for r in held.sequence(db) if r["offset"] is not None)
state = held.endpoint(db, row)
print(row["key"], row["status"], row["flags"])
print(state.values.shape, state.analysis["contact"]["pair"])
print(row["initial_input_pN_nm"], row["final_input_pN_nm"])
atoms = state.ase()  # optional
print(atoms.get_potential_energy(), atoms.get_forces().shape)
```

Each new endpoint holds 13,880 atoms with position in Å and internal force in eV/Å. The first 4,518 atoms belong to the driver. The other 9,362 belong to the follower. `state.assembly.initial` contains the atoms at the starting seat. When comparing displacement, account for the allowed rotation about the output hub at (81.5, 0, −5.75) Å. The energy in eV excludes the work of the applied torque. An endpoint can exist even if its solver missed a tolerance or its geometry failed inspection.

## Follow an older pose

The two earlier drawings contribute 128 reference measurements. We retain the diagnostic records and keys and link to their [original atom arrays](loaded-mesh.md#read-an-atomic-state). A null `offset` with a nonempty `source_key` identifies a reference. A null `state_sha256` means no terminal atom array was recorded.

```sh
python scripts/download_experiments.py loaded-mesh
```

```python
from atompile import held_shapes as held, loaded_gears

db = held.evidence("artifacts/experiments/held-shapes")
prior = loaded_gears.evidence("artifacts/experiments/loaded-mesh")
row = next(r for r in held.sequence(db) if r["source_key"] == "000-p-0")
state = held.endpoint(db, row, prior=prior)
print(state.row["key"], state.analysis["driver"]["total_pN_nm"])
```

The last value for the archived Uniform control is approximately 604.574 pN nm. The reader checks the earlier release digest and the signed record. `held.check_endpoints(db)` verifies every new state and recomputes endpoint geometry, contact and force moments. The paired [solver runs](flexible-finals.md#reproduce-the-calculation) separately checked energies and their derivatives in LAMMPS.

[Follow the same carbon pair across configurations](close-carbons.md#look-up-a-pair) using the drawing, a new isolated relaxation and the signed endpoint. The example reads local atom indices and distances from a small report with Python alone.

[Released Shapes](released-shapes.md) adds isolated controls, 18 aligned positions from this panel and the available endpoints after removing the driver and load.
