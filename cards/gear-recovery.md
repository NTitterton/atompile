# AtomPile Gear Recovery

**Work in progress.** One diamond gear returned to its starting coordinates within tolerance on 23 of 24 trials. Can a deliberately applied first load change that? Can moving material inside the rim help the unused gear? This snapshot keeps four controls before and after preparation and 88 equal-mass edits. All share the same mounting and exterior geometry.

[Open the reader](https://github.com/NTitterton/atompile/blob/main/docs/gear-recovery.md) · [How we selected the measurements](provenance/rules-return-exchange.json) · [Preparation](provenance/prepared-gears.json) · [Full repair comparison](provenance/return-exchange.json)

The original part passed 23 of 24 independently initialized cycles. A deliberate preparation push allowed 24 of 24. Six of the seven shortlisted edits also passed all 24 from a fresh relaxation, including the nominees of the unmodified model and two engineering controls. The three trained methods nominated the same edit, which passed 22. Two missing or unresolved force measurements counted as failures. These cases cover one starting drawing. The static calculations do not establish operating lifetime.

{{COUNTS}}

## Find the model's repair

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "trades", revision="gear-recovery",
                    split="screen", streaming=True)
for row in rows:
    if "league" in row["submitted"]:
        print(row["move"], row["cut"], row["fill"], row["gear"])
```

Each row describes one move in the original physical order. A cut and fill use indices in the uncut carbon lattice. Each drawing has its own atom ordering after cutting and replacing hydrogen. Keep these indices distinct. `submitted` records the nominations before the force calculations. `reversed` shows what a different prompt order would have selected. A shared nomination is one physical design.

## How to score an attempt

The unloaded position, signed push and release are linked by their trial record. For a pass the observed twist must lie between 20 and 40 millidegrees, the largest residual must be at most 0.01 Å, and the energy change after release must be within 0.00001 eV. Retain unresolved attempts as failures. Nominal torques are in pN nm. The reader checks every step from `plans` and `trials` against the summary in `loads`.

* The `untreated` measurements are a subset of [Rim Limits](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-limits). For the `prepared` samples use each gear's released state after the prior negative 1,265 pN nm pulse on sectors 0 and 4 as the new zero.
* In `screen` all 88 edits face that same pulse from fresh relaxation. `repaired` contains all 24 trials on each original nomination and the extra choices made with access to screening results. Identify those extra choices separately.
* `rotors/geometry` supplies all 93 drawings including the driver. The moving pair mass in millidaltons includes hydrogen. The driver row gives its own mass. Each available state holds coordinates in Å and internal forces in eV/Å. Hub reaction and applied loading are separate.

Preparation and the choice of failure to repair were retrospective. The parent, edited drawings and repeated loads are dependent. Treat the whole family as public practice material. The calculations test static deflection and recovery under the stated force field. There is no measured lifetime or rotating performance.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
