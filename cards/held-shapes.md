# AtomPile Held Shapes

**Work in progress.** Does relaxing both carbon gears change the apparent torque advantage of a design? The tables cover a fixed set of selected rims, a common driver, 32 input angles and both signs of the 925 pN nm output moment.

[Worked examples](https://github.com/NTitterton/atompile/blob/main/docs/held-shapes.md) · [Study plan](provenance/flexible-finals-plan.json) · [Report](provenance/flexible-finals.json) · [Historical atoms](https://huggingface.co/datasets/nicktitterton/atompile/tree/loaded-mesh)

The learned two-cut gear kept 30 of 32 usable reference poses. Its matched relaxed RMS input torque error was 133.18 pN nm against 134.53 for the reference. Search kept all 32 and added two. None of the six wheels covered all 64 signed poses. Excluding all cases with extra close carbon neighbors left no usable matches, even on the reference.

```python
from collections import Counter
from datasets import load_dataset

rows = load_dataset(
    "nicktitterton/atompile", "measurements", revision="held-shapes",
    split="signed", streaming=True,
)
print(Counter((r["drawing"], r["status"]) for r in rows))
```

## Read the evidence

Use `task` and `measurements` to reconstruct the paired comparisons. Use `rotors` for atomic numbers, local coordinates, anchor sites and connectivity. Each new pose with an endpoint has a zero-based `offset` in `states`. Check the status before including it in any comparison. The 128 earlier requests keep their original `source_key`. Their atom arrays remain in the linked Loaded Mesh dataset. A null state hash means there is no recorded endpoint.

Each state contains 4,518 driver atoms followed by 9,362 follower atoms. Positions are in Å, forces in eV/Å, energies in eV, and signed torques in pN nm. The `turn` column counts driver tooth pitches. Starting and final lag use follower pitches. Two independent calculations on one Spark checked each new response. These are local equilibrium attempts at zero temperature. They leave motion, efficiency, wear and fabrication open.

Rows include the answers. Group related rims, rotations and historical references together when splitting data. All signed poses for one wheel share its geometry. Repeated calculations verify measurements and add no independent examples.

## Tables

{{COUNTS}}

## Credits

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). New cuts at the teeth and core include added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
