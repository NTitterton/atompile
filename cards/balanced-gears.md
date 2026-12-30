# AtomPile Balanced Gears

**Public practice data, work in progress.** Which changes to a small carbon gear matter for bending under load? Keep the same material inside while cutting the teeth down, compare two interiors at equal mass, or keep the whole drawing fixed and change the force law.

[Inspect a loaded state](https://github.com/NTitterton/atompile/blob/main/docs/balanced-gears.md#inspect-a-loaded-state) · [Five chains](https://github.com/NTitterton/atompile/blob/main/docs/five-chains.md) · [Balanced rim](https://github.com/NTitterton/atompile/blob/main/docs/balanced-rim.md) · [Force choices](https://github.com/NTitterton/atompile/blob/main/docs/force-choices.md) · [Paired chains](https://github.com/NTitterton/atompile/blob/main/docs/paired-chains.md) · [Two Rims](https://github.com/NTitterton/atompile/blob/main/docs/two-rims.md)

At the smaller diameter, four of 68 tested drawings passed the bending and return test, 58 bent too far and six were unresolved. Only CD also met the joint mass and shaft limits. The pair weighs 112,412.754 Da and reached a peak of 39.91450 millidegrees. At the closer drive spacing, it passed 21 of 64 starts under the 925 pN nm brake. All 21 were speed controlled. No tested compact drawing qualified across all starts. [Compare the tests](https://github.com/NTitterton/atompile/blob/main/docs/compact-drive.md).

{{COUNTS}}

## Read the light tables first

```python
from datasets import load_dataset

records = load_dataset("nicktitterton/atompile", "trials", revision="balanced-gears",
                       split="compact", streaming=True)
for t in records.take(3):
    print(t["mask"], t["pair_mDa"] / 1000, t["field"], t["result_json"])
```

Load the `rules`, `plans` and small `readings` arrays to recalculate compliance. Each complete trial has nine points. Apply 0, +1,000, 0, −1,000, 0, +1,000, 0, −1,000 and 0 pN nm. Unresolved cases retain any saved prefix. The hub is fixed and the rim rotates as one piece. Deflection is measured from the first relaxation at zero torque in millidegrees. Every `states` row has one position in Å and one internal force in eV/Å per atom. Energy is in eV. Applied torques and fixture reactions are separate. Profile 975 produces the smaller diameter. Pair mass includes the driver, follower and hydrogen caps. Only the follower is loaded.

The `attempts` table includes invalid and repeated proposals. The `chains` split of `trials` covers 30 geometrically admissible subsets, `compact` has 68 distinct shapes, `forces` has 35 tests on seven shapes and `pairs` repeats six two-chain drawings in all five interactions. These six also appear in `chains`. Their original interaction is deliberately repeated. The `transfer` split adds 46 trials under two force models on 23 drawings. One transfer in `plans` exceeded its geometry limit and received no measurement. Seventeen measured trials serve as prior controls. These splits are related studies. Group by parent and `carbon_sha256` across profiles. Use `follower` for the complete atomic drawing, and `state_sha256` to detect repeated equilibrium states, including earlier AtomPile experiments. Keep force fields separate. Never mix absolute energies from different interaction models.

The [separate brake test](https://github.com/NTitterton/atompile/blob/main/docs/compact-drive.md) uses three of the same compact drawings. Read `drive/compact` for the selected structures and rules, and `launches/compact` for 768 motions. Each mounting must pass the same starts on two time grids. Match `body` through the drive plan’s `carbon_sha256` to the compliance rows. The nominal brake is 925 pN nm. The table records achieved torque and a separate check on the 80 eV energy limit.

The static measurements use isolated followers at zero temperature. In the separate drive test both gears are rigid. These tests cannot establish how a flexible pair would rotate, wear or be made. The parameter files and LAMMPS executable are external to the dataset. [Solver setup](https://github.com/NTitterton/atompile/blob/main/docs/force-choices.md#reproduce-the-comparison).

The gear geometry derives from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Changes include tooth cuts, interior cavities, restored carbon chains and hydrogen caps. Keep [the original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv) · [Selections](provenance/balanced-rim-plan.json) · [Force models](provenance/rules-force-choices.json)
