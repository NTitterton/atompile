# AtomPile Open Exchange

Where can a gear give up material to strengthen its weakest response? A designer chooses a carbon chain to remove and another place to put it. Both paths have the same length. The new drawing must keep the number of carbon and hydrogen sites, the number of carbon bonds, and the total mass. A second player chooses which part of the rim to load. Both must commit before the response is known.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/open-exchange.md) · [Reader and CPU game](https://github.com/NTitterton/atompile/blob/main/docs/exchange-tables.md) · [Rules](provenance/open-exchange.json) · [Results](provenance/results.json) · [Adapters](https://huggingface.co/nicktitterton/nanollm/tree/exchange-players)

{{COUNTS}}

## Find a pair of compatible chains

```python
from datasets import load_dataset

train = load_dataset("nicktitterton/atompile", "games", split="train",
                     revision="open-exchange", streaming=True)
row = next(r for r in train if r["moves"])
print(row["id"], row["moves"])
cut, fill = row["pairs"][0]
print(row["chains"][cut]["sites"], row["chains"][fill]["sites"])
```

Join games and measurements within each split on `id`. The inventory records all 996 training and 440 evaluation parents, including any without a legal trade. The latter have no prompt or gain matrix. Only the instruction and rounded chain fields go to a player. The decoder receives a mask of feasible pairs. Other columns are for inspection, geometry and scoring.

- `games` gives the carbon sites missing from the reference, chain descriptions, original and reversed text, and allowed pairs in physical order. Site indices and chain indices are zero based. The angle is in degrees. Radius and height are in tenths of an ångström. The estimate in ppm uses the static parent displacement at the whole rim. See the [screen codes](https://github.com/NTitterton/atompile/blob/main/src/atompile/open_exchange.py) for exclusions.
- `rotors` gives S8 and H16 before and after tooth edits on H16. Use the [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/exchange_tables.py) to apply any exchange, rebuild the hydrogen caps and check composition and pair mass. Positions are in Å and pair mass in millidaltons.
- `measurements` gives one vector of sixteen signed integer changes per legal pair. The first eight are counterclockwise 45° arcs. The last eight are offset by 22.5°. Each value is the stiffness gain in ppm relative to the same parent under the same local torque in an uncalibrated linear spring network. The reserved failure value is −1,000,001. The JSON record includes parent stiffness and numerical checks.
- `coefficients` holds the fitted linear control. `decisions` gives each chosen pair or tester sector, the unrounded model scores in presentation order and the four deterministic controls. Empty games have no submissions.

## Scoring

Use the bounded gain `g / (2000 + abs(g))` or −1 for a numerical failure. Give half the weight to the worst gain and half to the attacked sector. Report the worst bounded score at deployment. A separate pass requires at least 2,000 ppm in all eight directions.

**The list-based policies did poorly on new exchanges.** Across 440 evaluation drawings, the designer trained in self-play met the 0.2% gain in all eight directions on 66 of 1,320 choices (5%), down from 66.63% on its training drawings. Supervision alone reached 16.06% on evaluation. A cheap physical estimate reached 73.41%. The mean score on the weakest gain fell by 0.04860 from supervision to self-play, with a drop in all three seeds. These are ideal spring tests on a single family. Use these adapters as reproducible baselines.

The parent geometries also appear in [Sectors](https://huggingface.co/datasets/nicktitterton/atompile/tree/sectors). Evaluation excludes possible training trades in both directions, earlier test trades and known training children. Training includes earlier controls. Keep related search histories together. The test responses and submissions are now public practice. This is a static spring calculation on a single family of drawings. No motion, atomistic performance or experimental durability is implied.

The calculations derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We exchanged chains on hollowed gears, capped the cuts and calculated responses to local torques. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv)
