# AtomPile Balanced Cuts

**Work in progress.** How many equal-mass drawings should you test before settling on a carbon gear? This edition pairs a drawing and ranking study with predictions for eight signed loads. It contains 207 balanced wheels in four mass classes and the original stock geometry needed to reconstruct them.

[Search and reconstruction](https://github.com/NTitterton/atompile/blob/main/docs/all-cuts.md#play-a-search-budget) · [Eight Signs](https://github.com/NTitterton/atompile/blob/main/docs/eight-signs.md) · [Frozen rankings](provenance/all-cuts-ranks.json) · [Results](provenance/all-cuts.json)

Only `one-02` passed all eight loads and releases at 1,070 pN nm. The pair was 196.375 Da over the mass budget. Self-play and the prior both reached six of eight on their first try in the lightest class. All 83 drawings at that mass missed both directions across sectors 2 and 6. Among the 196 fresh wheels, logistic regression gave a Brier score of 0.116451 and self-play 0.169032. Lower is better. The signed tests concern static compliance. Motion requires separate tests.

## Try a forecast

```python
from datasets import load_dataset

questions = load_dataset(
    "nicktitterton/atompile", "questions", revision="balanced-cuts",
    split="forecaster", streaming=True,
)
print(next(iter(questions)))
```

Use `inspector` for the second player. Each wheel appears in four orders. Keep all four orders and all eight loads together. The 88 historical training rows include the 11 earlier Four Cuts nominations. The evaluation group has 196 other wheels. These share the same stock gear.

{{COUNTS}}

## Table guide

* `drawings` lists proposed layouts, including rejected ones. The geometry splits of `rotors` and `cuts` support reconstruction. `rankings` gives a fixed order for each policy and mass. Make your choices before opening measurements.
* `training` holds historical examples. `inputs` and `questions` contain the evaluation requests. `readouts` holds binary32 model scores. `decisions` gives the forecasts and inspector weights. Mass is in millidaltons and input angles are in millionths of a degree.
* `trials` holds the original records and `loads` gives one grade per direction. Both separate the 11 previous nominations from the 196 fresh wheels. `plans` includes outcomes. Do not supply it to a competitor.

Each direction starts from rest with a nominal 1,070 pN nm torque. A valid pass requires 20–40 millidegrees of twist along that torque and recovery on release. These isolated force-field simulations cannot demonstrate durability, continuous motion or fabrication.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Body and tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
