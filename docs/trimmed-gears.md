# Follow a cut through the gear

How does a design move from a list of lattice sites to a force on each atom? In [Edge Trimming](edge-trimming.md) two searches enlarge nine irregular openings on the same starting gear. Each proposal removes **one connected chain** of two to ten carbons. The AtomPile tables keep all 2,604 choices, including the 728 that would put too much mass on one side.

## Recover the chain choices

Get the [public trimmed-gears tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/trimmed-gears) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py trimmed-gears
```

The first part needs only `plans/settings` and the relevant `cuts` split. Step zero is a choice on the starting shape. In the reader’s list of bodies, zero cuts gives the starting shape itself. The last accepted step on each path takes the mass just below 88% of the original solid pair.

```python
import json
from pathlib import Path
from atompile import trimmed_gears as t

pin = json.loads(Path("reports/trimmed-gears-dataset.json").read_bytes())["sha256"]
db = t.evidence("artifacts/experiments/trimmed-gears", sha256=pin)
for policy in ("weakest", "mean"):
    walk = list(t.bodies(db, policy))
    for i in (1, 16, 48, len(walk)-1):
        before, after = walk[i-1:i+1]
        saving = before["mass_mDa"] - after["mass_mDa"]
        print(policy, i, after["chain"], saving/1000, min(after["k_A2"]))
```

At cut 48 the two policies both reach **121,317.386 Da**, yet produce different openings. Compare `carbon_sha256` and the remaining stiffnesses along the four opposite sector pairs. The ordered list `removed` refers to carbon sites in the initial lattice. Each `chain` refers to the same numbering. The atom numbers in a finished drawing change after deletions and capping.

## Compare the two searches

The following examples use the same `db`. Add `heritage/free` to recover the four control choices from the earlier free search and check that the fifth budget had no candidate. These 1,152 rows are also in [Rim Limits](rim-limits.md). They are the same proposals. Add `trials/followup` and `loads/followup` for the twelve AIREBO tests.

```python
choices = t.selection(db)
scores = t.grade(db)
for mode, path in choices["paths"].items():
    for cap in ("91", "90", "89", "88"):
        slot = path["slots"][cap]
        key = slot["tag"]
        gear = scores["all_drawings"]["gears"][key]
        print(mode, cap, slot["cuts"], gear["mass_mDa"]/1000,
              gear["main"]["passed"], gear["passing_pairs"])
print("Best of the two paths", scores["trimmed"])
print("Same mass limit", scores["matched"]["92"])
```

The primary decision requires all four opposing pairs in both directions. A separate spread load measures the same gear under a different distribution of the same torque. The control comparison selects from historical proposals up to each regular winner’s mass. Keep the control and the trimmed searches separate when comparing winners.

## Inspect one release

Add `rotors/geometry` and the desired range in `states/followup`. The first state offset counts rows within the split, starting at zero. The reader verifies the drawing, stored forces, applied torque and release against the trial. Missing force solves stay in the trial even if no coordinates were stored.

```python
trial = next(row for row in t.trials(db) if row["saved"] > 1)
for state in t.points(db, trial):
    if state.step == "release":
        print(state.gear["gear"], state.name, state.record["energy_eV"])
        print(state.data.shape, state.projections())
        break
```

The first three columns of `state.data` are Cartesian coordinates in Å. The next three are internal forces in eV/Å. `state.projections()` reports eight rotations from the unloaded reference in millidegrees. Install ASE to call `state.ase()` and inspect the atoms, their site indices and which carbons were held. Keep both paths and the earlier controls together when splitting data.

## Repeat the archive check

With the [simulation environment](../AGENTS.md#checks), use the archived reports and the atom files from [both passes](edge-trimming.md#measure-a-nominated-gear). For a fresh build use a new `--folder` and put aside any existing Trimmed Gears dataset and audit receipts first. The `--root` directory must contain `edge-trimming/first`. The audit reads from the packaged tables and the checkout. It does not need the original simulation directories.

```sh
python scripts/workshop/pack_trim.py build --root "$STATES_PARENT"
python scripts/workshop/pack_trim.py audit --sha256 "$MANIFEST"
python scripts/workshop/pack_trim.py audit --sha256 "$MANIFEST" --verify
```
