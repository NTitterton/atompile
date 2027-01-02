# AtomPile Second Gears

**Work in progress.** Can a lighter version of a carbon gear keep turning and recover after twisting in both directions? Start with a gear pair that did both in simulation. Remove two more chains from the driven gear and fill one gap. Then evolve the internal supports without changing the new mass. Compare a simple spring calculation and four GPT-OSS-120B policies at each of three lighter masses.

[Study and examples](https://github.com/NTitterton/atompile/blob/main/docs/second-split.md#recover-a-second-split) · [Rules](provenance/rules-second-split.json) · [Nominations](provenance/second-ballot.json) · [Loads](provenance/second-split.json) · [Launches](provenance/second-drive.json)

Of the 3,395 different drawings, the six methods together nominated 13 for eight signed load tests. All 13 bent too far across the same diameter. The closest miss weighed 121,861.998 Da with its driver. It passed six load tests and recovered after all eight. It kept all 32 starts on both time grids with the same controller as the heavier parent. Brake work per unit mass fell by 0.0066%. This was a diagnostic drive. Only the parent met both specifications.

## Read a drawing

```python
from datasets import load_dataset

rows = load_dataset(
    "nicktitterton/atompile", "wheels", revision="second-gears",
    split="geometry", streaming=True,
)
wheel = next(iter(rows))
print(wheel["carbon_sha256"], wheel["mass_mDa"], wheel["visits"])
print(wheel["root"], wheel["loss"], wheel["generation"], wheel["turn"])
```

The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/second_gears.py) rebuilds local coordinates in angstroms, bond indices and hydrogen caps. Use `rotors`, `cuts`, `paths`, `parents` and `edits`. The optional `wheels` index gives one row per distinct drawing. The original builder and the independent reader agreed on every atom and bond in the index.

{{COUNTS}}

## How to use the tables

* `edits` uses carbon indices in the original stock gear. The `parent` hash names the immediately preceding geometry. `loss` counts missing carbons relative to the qualified starting gear. There are two fewer hydrogens on every new wheel. Pair masses use millidaltons. Bond indices and proposal numbers start at zero.
* Join `springs` to `edits` by carbon SHA-256. `ancestor` identifies the first split at the new mass. A spring margin uses units of 10⁻⁸ millidegrees and is negative outside the 20–40 millidegree target. `stages` retains the move counts and the menu summaries for each generation.
* Join `forecasts` to `cases` by drawing. Each method predicts eight signed results, averaging four sign orders. Adapted methods also average three training seeds. `rank` starts at one within a mass and method. `input_index` groups identical rounded inputs. The `plans` table includes the encoded model readouts and controls. It also includes outcomes.
* `tickets` lists all 18 nominations, including ties. Join `drawing` to `gear` in `loads` for the eight static attempts at 1,070 pN nm. A pass requires a resolved twist in the target range and recovery after release. `holds` stores the tests for each drawing. Only the distinct nominated designs receive these tests. The decisions use the original estimated twists, with the model inputs rounded to microdegrees.
* The original wheel and a single selected candidate receive motion scores. Join `starts`, `signals`, `intervals` and `trials` by trajectory ID. Each interval lasts 672 ps. `matched` pairs two timesteps and gives zero work for a missed start on either one. The control reuses published [Split Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-gears) measurements.

The complete archive contains outcomes, including in `plans`. Descendants share a parent design and often the exact same atoms. Treat the full study as one related family for train and test splits. The flexible static calculations and rigid drive simulations are separate. They cannot establish fatigue life, synthesis or real-world operation.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Interior edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
