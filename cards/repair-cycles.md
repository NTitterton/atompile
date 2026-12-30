# AtomPile Repair Cycles

**Public practice data, work in progress.** Follow four repairs across 24 pushes in two orders, carrying the released positions into the next push. Each repair exchanges eight carbons. All have the same pair mass of 130,736.706 Da and passed the [independent screen](provenance/steady-patch.json).

[Reader and fields](https://github.com/NTitterton/atompile/blob/main/docs/repair-cycles.md) · [Scoring rules](provenance/rules-repair-sequences.json) · [All 192 outcomes](provenance/repair-sequences.json)

All four repairs returned on all 48 steps, with all 200 unloaded states within 0.53% of the A to B distance from the original local shape. The untreated parent passed 23 of 48. The trained players’ first choice passed 15 of 48. Neither control enters the eight paths here. See [Repeated Loads](https://huggingface.co/datasets/nicktitterton/atompile/tree/repeated-loads) for both controls. These are screening discoveries and carry no model credit.

{{COUNTS}}

## Follow one candidate

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "cycles", revision="repair-cycles",
                    split="descending", streaming=True)
for row in rows:
    if row["role"] == "edit-19":
        print(row["index"], row["deflection_mdeg"], row["drift_A"],
              row["loaded"], row["after"], row["passed"], row["patch_pass"])
```

The mechanical test measures twist, return to the previous state and drift from the first state. The local shape test follows 29 sites on the rim. At release, a shape within a quarter of the distance from the original patch A to the displaced patch B counts as A. Both orders must pass every mechanical test and every unloaded patch test. A missing measurement after a stopped run counts as failure.

The states follow the isolated follower in a static AIREBO calculation with positions in Å and forces in eV/Å. Pair mass includes the S8 driver in the drawings. Trials include the compact records and 29-site positions. Keep these four screen discoveries together with their parent and the independent measurements for reuse. The histories give no estimate of wear or continuous operation.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
