# AtomPile Bridge Search

**Work in progress.** Which pairs of paths can work together to keep a carbon gear light and compliant? The three design spaces contain 2,424,022 ways to remove six interior carbon paths and restore two. Every design uses the same teeth, driver and reference wheel. Only a subset reached geometry inspection and spring measurements. A much smaller subset received static force tests at 1,070 pN nm.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/two-bridges.md#explore-the-two-bridge-designs) · [Search rules](provenance/rules-bridge-game.json) · [First choices](provenance/bridge-choices.json) · [Force tests](provenance/two-bridges.json)

Of 2,424,022 possible programs, 3,164 had full spring calculations. None passed all eight estimated twists. The 30 nominations produced 13 different wheels for force-field tests. They passed 54 of 104 signed loads. No wheel passed all eight. A self-play nominee at 121,998.151 Da passed five. Across the three masses the highest count was six, on a heavier wheel chosen by individual edit estimates.

The 768 comparisons on the independent sample used the spring calculation. Ridge regression picked the best of four 736 times, supervised GPT-OSS 729 times and each of the fixed-opponent and self-play ensembles 728 times.

## Start with one program

```python
from datasets import load_dataset

programs = load_dataset(
    "nicktitterton/atompile", "programs", revision="bridge-search",
    split="minus24", streaming=True,
)
print(next(iter(programs)))
```

Program indices start at zero within each of `minus16`, `minus20` and `minus24`. An index is the row position in that split. Six increasing cut IDs are in 0–19 and two increasing restoration IDs are in 0–76. The savings are measured in carbons. All three designs also remove eight hydrogen atoms. The corresponding driver and wheel masses are 122,094.239, 122,046.195 and 121,998.151 Da.

{{COUNTS}}

## Reading the outcomes

* `rotors`, `cuts`, `paths` and `inspections` suffice to rebuild any eligible inspected gear. An absent inspection means we did not check the full geometry. See the [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/bridge_drawings.py).
* `interactions` has the 97 individual and 4,612 pair measurements. It uses 20–96 internally for restorations. Divide each integer correction by 10⁸ for the fractional change in compliance. `questions` describes 1,686 pairs containing at least one cut. `readouts` gives the six model scores for A, B, 0, 1, 2 and 3 in that order. Ignore the ten padding rows per player. The 2,926 restoration-only pairs carry a mechanical correction alone.
* `training` is the earlier five-cut, one-restoration inventory. It contains both sides of the [Support Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/support-repairs) split. Exclude the entire table and all derived players from any holdout on that task. The new test is transfer to **eight** edits on this same parent lattice. `coefficients` gives the fitted ridge baseline.
* `nominations` records each shortlist and an independent sample. The 17 designer scores and 16 predicted axes in `forecasts` follow the order in [bridge-choices.json](provenance/bridge-choices.json). The energy proxy uses a sum of signed parts per million. Other ranking scores use the units defined in the [search code](https://github.com/NTitterton/atompile/blob/main/src/atompile/bridge_search.py). The `springs` table contains simultaneous spring results. Per-axis signed margins are in 10⁻⁸ millidegrees and clipped to ±10 millidegrees. Preserve groups of four in sample order. A gear can be nominated by many methods.
* `trials` and `loads` describe every selected force test, with all eight signs per drawing. Keep all signs together. The tests cover isolated static deformation and release. They cannot establish continuous operation, fatigue life or fabrication. `plans` includes outcomes and protocol files. Keep it away from competitors.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Body and tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
