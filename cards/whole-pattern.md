# AtomPile Whole Pattern

Choose all sixteen teeth of a hollow diamond gear, then evaluate that drawing against eight signed loads on a CPU. Each tooth has four equal-mass cuts. At each angle, no more than four of the variable tooth groups are in contact range. Tabulating those local combinations lets you score all 4,294,967,296 possible drawings at the measured mountings, including the penalty for failing the balance limit.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/whole-pattern.md) · [Play on a CPU](https://github.com/NTitterton/atompile/blob/main/docs/pattern-tables.md) · [Rules](provenance/whole-pattern.json) · [Results](provenance/results.json) · [Adapters](https://huggingface.co/nicktitterton/nanollm/tree/pattern-players)

{{COUNTS}}

## Read a request

```python
from datasets import load_dataset

train = load_dataset("nicktitterton/atompile", "games", split="train",
                     revision="whole-pattern", streaming=True)
row = next(iter(train))
print(row["site"], row["band"], row["loads"])
print(row["prompt"])
```

Within each split join on `id`. Sites are combinations of two shaft settings and an integer register. Each training site has sixteen overlapping load bands. Test sites have fifteen. A player sees a request and chooses all cuts simultaneously. A tester chooses a signed load without seeing the drawing.

In 480 public test requests across four new shaft offsets, the average worst-load cost fell **3.42%** from supervision to self-play (35,734.17 to 34,510.53 in squared pN nm, three seeds). Training against uniform loads did better at 33,890.71. The unchanged model scored 33,284.54. A simple repeated nominal tooth scored 33,306.89. With the measurements available, optimizing all sixteen cuts gave 2.60% less mean cost than optimizing a single repeated cut. These comparisons apply to the stationary test grid. [Finer sampling changed an earlier ranking](https://github.com/NTitterton/atompile/blob/main/docs/mixed-teeth.md#what-happened-between-the-sampled-angles). Smoothness does not establish transmission efficiency or operation under deformation.

## Measure the response

- `rotors` and `edits` locate atoms and their bonds, including hydrogen caps. The `layouts` table preserves the Small Rim and Mixed Teeth catalogs. The [drawing reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/gear_rims.py) can also build a fresh balanced word of sixteen digits, one per tooth. All pairs in the game weigh 115,570.736 Da. Each digit selects the row omitted from the cut. Codes 0 to 3 mean lower+, lower−, upper+ and upper− in that order.
- `panels` stores one file per site. The load index varies fastest within a base-four assignment to the listed teeth. Read positive then negative at each increasing magnitude. Training has 38 signed loads and test has 36. The 256 angles advance by 1/16 of an input pitch from `phase_32` / 32. The shaft settings are in thousandths of an Å.
- Each signed tick is 0.001 pN nm of input torque error relative to half the signed load. The seven codes from −2³¹ to −2³¹ + 6 are stops. See the [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/pattern_tables.py). Cap successful magnitudes at 3,000 pN nm, charge 6,000 at a failed angle, square and average. Add 6,000² for any of the 17,619 codes in `excluded`. These move the follower's center more than 0.05 Å from the shaft.
- `targets` contains the best balanced training patterns for **mean** cost. `decisions` records the model logits and choices, including testers. `outcomes` contains integer sums of squared ticks for each selected pattern and load. Divide each by 256 × 1,000². Unclipped sums are decimal strings or null for incomplete runs. Keep the three hindsight searches out of a blind comparison. `checks` gives full-gear measurements for a fixed subset with a second, denser angular grid.

All drawings derive from one family. The 480 test requests have only four distinct pairs of offsets. Keep related sites and neighboring load bands together. The original test outcomes are public here. Use different conditions to evaluate a new method. This is a rigid stationary contact calculation. It does not measure power delivery, elastic response, durability or experimental performance.

The calculations derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We removed carbon and surface groups, capped the cuts, varied the mounting and calculated torque responses. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv)
