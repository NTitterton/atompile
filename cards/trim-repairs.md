# AtomPile Trim Repairs

**Work in progress. Public practice data.** Compare 13 lighter versions of the same diamondoid wheel under 1,070 pN nm. Then move a chain on two of those designs without adding mass. The fixed roster includes seven distinct repairs nominated by five methods. Each of the 20 drawings has eight signed force-field measurements or explicit failure records.

[Reader and replay](https://github.com/NTitterton/atompile/blob/main/docs/trim-repairs.md) · [Drawing selection](https://github.com/NTitterton/atompile/blob/main/docs/trim-service.md) · [Repair comparison](https://github.com/NTitterton/atompile/blob/main/docs/trim-exchange.md) · [Earlier controls](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-service)

**One of the 13 trims passed all eight signed loads.** Step 33, at 122,416.605 Da, also passed all 64 speed-controlled starts. It missed 16 starts under constant torque. Step 34 weighed 122,294.479 Da and passed five signs. Exchange 42 restored all eight without adding mass. It was the only qualifying child among the seven selected exchanges.

{{COUNTS}}

## Did the repair work?

```python
from datasets import load_dataset

choices = load_dataset("nicktitterton/atompile", "decisions", revision="trim-repairs",
                       split="selected", streaming=True)
for row in choices:
    print(row["method"], row["gear"], row["before"], row["after"], row["repaired"])
```

The two model methods use policies trained with a learned or uniform opponent. The controls use a fixed prior, a raw estimate or all the spring solves. The same gear can have several nominations. `before` and `after` count the passing push and release tests out of eight. A repair requires a failing parent and eight passing outcomes after the change. Use the `gained` and `lost` lists to see whether individual directions improved.

The `options` table includes 247 legal exchanges. Its `remove` and `fill` arrays use carbon IDs from the starting material. Only rows with a `measured` key other than null have a child in the static experiment. Missing measurements provide no label for those changes. Static array positions use Å and forces use eV/Å. Moving mass includes both gears and their hydrogen atoms.

Motion is a separate rigid calculation on selected trims. Only those drawings have matched launches and torque floors. One complete drive score needs all required starts at both 5 and 1.25 fs plus all eight static tests. The separate [Exchange Drive](https://github.com/NTitterton/atompile/blob/main/docs/exchange-drive.md) study tests the step 34 children in motion. Those launches are outside this package. The parent starts used for comparison are available in Gear Service. These are simulations of related shapes. Neither fatigue life nor the performance of a real machine follows from them. Use the physical family as a grouping variable and expect overlap with the earlier trimming studies.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Interior edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
