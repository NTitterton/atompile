# AtomPile Torque Levels

**Work in progress.** How much static torque can an atomistic gear pair take at a fixed mass? Four pairs weigh 121,998.151 Da each. A fifth test condition uses a second resting shape of one of those drawings. Every signed test begins at its designated zero, goes to 535 pN nm, then to a listed level with the same sign and back to zero if both increments resolve without damage.

[Study and examples](https://github.com/NTitterton/atompile/blob/main/docs/tested-torque.md#compare-the-torque-levels) · [Protocol](provenance/rules-tested-torque.json) · [Bids](provenance/rules-torque-bids.json) · [Results](provenance/tested-torque.json)

The highest tested level to clear all eight signs was 1,060 pN nm for Shared, 1,050 for Spring and Loss, and 1,045 for Shifted. Original never passed all eight. On the four original drawings, GPT-OSS-120B after self-play and logistic regression both earned 750 pN nm per drawing. A rule with access to earlier measured responses earned the maximum of 790.

## Compare load levels

```python
from datasets import load_dataset

levels = load_dataset(
    "nicktitterton/atompile", "levels", revision="torque-levels",
    split="test", streaming=True,
)
for row in levels:
    if row["arm"] in ("original", "shifted"):
        print(row["arm"], row["peak_pN_nm"], row["passes"], row["misses"])
```

Each level requires four signed pairs, eight passes in all. A passing load must reach 20 through 40 millidegrees in the requested direction at the final level, inclusive. The ordinary recovery check includes maximum movement at most 0.01 Å from that starting state and absolute energy change at most 0.00001 eV. The grid skips from 1,000 to 1,040 and then increases by five through 1,070 pN nm. Draw no inference about untested levels.

{{COUNTS}}

## Tables and joins

* Reconstruct the drawings from `rotors` and `cuts` with the [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/torque_levels.py). The `starts` table records five initial conditions. The `states` table has full coordinates in Å and bare force vectors in eV/Å for the Original and Shifted starts in common local order. They differ by more than 0.01 Å at 1,228 atoms. No rigid alignment was applied.
* Join `paths` and `loads` on `arm`, `peak_pN_nm` and `sign`. The test split has all 320 attempts. The history split has 24 earlier controls repeated within those 320. The requested signed level and last attempted load can differ. The record preserves stopped and damaged states, missing angles and recovery failures. The `levels` table summarizes eight signs per condition and level.
* `questions` contains four direct bids and 28 forecasting questions on the four familiar drawings at the seven lower levels. For a clean evaluation give competitors only the relevant split. `training` holds the 88 historical Eight Signs examples. `inputs` records each test case in millidaltons, pN nm and millionths of a degree. The `id` field in this table is the zero-based forecast position.
* `contexts` and `readouts` join on `id` and `shift`. They preserve 112 model queries with eight markers each and all 34,048 float32 scores from GPT-OSS-120B and its 18 archived adapters. `decisions` contains probabilities and inspection weights in the original eight-sign order. `bids` holds one offer per player and drawing. Zero is an abstention. Only eight passes earn the offered torque. `plans` includes outcomes and must stay out of model inputs.

Prior tests informed the torque range. A model may recognize every drawing. Keep the two starting shapes together and never split a wheel across signs, torques or alternate presentations. This experiment compares static deformation in one design family. It cannot establish continuous operation, fatigue life or manufacturability.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Body and tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
