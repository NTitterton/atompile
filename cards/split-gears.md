# AtomPile Split Gears

**Work in progress.** Can a pair of gears weighing less than 122,000 Da take a load in both directions and turn reliably? Start with four closely related gears and exchange carbon chains. Each first move cuts two paths and fills one, creating an extra bond at equal carbon count. Two other budgets remove one or two more carbons. A search explores each new composition.

[Study and examples](https://github.com/NTitterton/atompile/blob/main/docs/split-paths.md#rebuild-a-split-wheel) · [Search](provenance/rules-split-paths.json) · [Nearby torques](provenance/rules-split-window.json) · [Launches](provenance/rules-split-drive.json)

One of 17 tested wheels passed all eight signed loads at 1,070 pN nm. Its pair weighs 121,984.124 Da. It also passed every signed load at 1,065 and 1,075 and all 32 starts at both time steps. Its parent passed 31 starts. Recovering a single start accounts for 99.07% of the increase in credited brake work. The static and moving tests use separate flexible and rigid models.

## Read a drawing

```python
from datasets import load_dataset

rows = load_dataset(
    "nicktitterton/atompile", "wheels", revision="split-gears",
    split="geometry", streaming=True,
)
wheel = next(iter(rows))
print(wheel["carbon_sha256"], wheel["mass_mDa"], wheel["visits"])
print(wheel["root"], wheel["loss"], wheel["generation"], wheel["turn"])
```

The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/split_gears.py) rebuilds local coordinates in angstroms, bond indices and hydrogen caps. Use `rotors`, `cuts`, `paths`, `parents` and `edits`. The optional `wheels` index gives one row per distinct drawing. The original builder and the independent reader agreed on every atom and bond in the index.

{{COUNTS}}

## Follow a visit through the tables

* A carbon hash identifies the sorted deleted sites of the mask 963 follower, encoded as little-endian signed 64-bit integers. The follower hash covers the finished atom numbers, coordinates and bonds. `loss` counts additional carbons removed from the named starting gear. Mass covers both gears in millidaltons.
* Join `edits` and `springs` on `root`, `loss`, `generation` and `turn`. Generation zero makes the split. Subsequent moves keep the new composition. Two calibrations predict signed deflections from the four elastic stiffnesses. Margins use units of 10⁻⁸ millidegrees. `stages` records the proposed exchanges and skips by source menu. `tickets` relates 36 choices to the finalists. Count a shared drawing only once for physical measurements.
* In `holds` and `loads`, the middle level uses 1,070 pN nm on the 17 finalists, four starting wheels and one heavier single-cut control. The low and high levels use 1,065 and 1,075 pN nm on a five-wheel subset. Each diameter has two signs. A valid twist in the inclusive 20–40 millidegree band only earns a pass if the wheel returns. Unresolved states earn no credit.
* Join `starts`, `trials`, `signals` and `intervals` by trajectory ID. Each drive starts from rest. It gets three 672 ps intervals without a reset. `matched` records the conservative score across the two timesteps, with zero work credit for any miss. The single reference wheel is the measured parent 032. The archived trajectories preserve the commanded motor and the brake separately.

The complete archive contains outcomes, including in `plans`. Descendants share a parent design and often the exact same atoms. Treat the full study as one related family for train and test splits. The flexible static calculations and rigid drive simulations are separate. They cannot establish fatigue life, synthesis or real-world operation.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Interior edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
