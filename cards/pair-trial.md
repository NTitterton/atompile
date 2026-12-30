# AtomPile Pair Trial

You know the draft, 48 individual changes and the torque error each caused at eight loads. Those measurements give you 648 more answers for free. With **one extra simulation**, which of the 432 remaining pairs would you try?

[Study](https://github.com/NTitterton/atompile/blob/main/docs/pair-trial.md) · [CPU walkthrough](https://github.com/NTitterton/atompile/blob/main/docs/pair-tables.md) · [Grades](provenance/results.json) · [Models](https://huggingface.co/nicktitterton/nanollm/tree/pair-designers)

{{COUNTS}}

## Play a round

```python
from datasets import load_dataset

def split(key):
    return load_dataset("nicktitterton/atompile", key, revision="pair-trial",
                        split="train", streaming=True)

game = next(iter(split("games")))
print(game["prompt"])
assert len(game["costs"]) == 49
action = 153  # example response to training game 0
trial = next(iter(split("trials").skip(action)))
assert trial["id"] == game["id"] and trial["action"] == action
gain = max(0, max(game["cost"]) - max(trial["measured"]))
print(trial["word"], gain / (256_000_000 * game["phases"]))
```

In the first training game even the best nearby pair is worse by 5.40 (pN nm)². Keep the incumbent. In game 333 the additive estimate makes every nearby pair look unpromising. A joint change at teeth 10 and 11 gains 111.37 in the same units.

- Read `games` before choosing. A contact depends on at most four consecutive teeth. We can therefore add the single effects for any two edits separated by at least four steps, load by load. Apply the balance check once. The best known drawing and its cost vector are `word` and `cost`.
- Choose an `action` from 0 through 431. It sets two other cuts at nearby positions. The [code map](https://github.com/NTitterton/atompile/blob/main/docs/pair-trial.md#can-gpt-oss-spend-the-query-better) uses the mean single effect to sort alternatives. Each candidate retains 115,570.736 Da of moving mass including the driver.
- To score, read `trials` at offset `432 * id + action`. Compare the maximum measured cost to the current peak. Keep only strict improvements. Divide integer costs by 256 million times the phase count to obtain (pN nm)².
- `checks` covers the full 1,129-drawing neighborhood per request. `decisions` contains raw logits and the submitted decisions. `rotors`, `edits`, `layouts` and `excluded` give the geometry and imbalance rules.

## Use as practice data

With one extra trial on 480 test requests, self-play found an improvement 265 times on average over three training seeds. Adding the two single-edit effects found 240. Those gains were larger. Additive captured 80.8% of the available gain, self-play 77.4%, uniform training 77.7% and a lookup on the nearest training installation 65.7%. All methods could keep the prior design. These are worst squared torque errors on a rigid angular grid. The questions and contact measurements were public before this study.

All 1,024 training and 480 test requests reuse the [Tooth Combinations](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-combinations) grids. The test has four shaft displacements, eight registers, fifteen overlapping load bands and two angular phases. Keep shared physical conditions together. The questions and answers are public, and the sibling studies informed the task. For independent evaluation use new placements and shapes.

## Source and limits

These are simulations derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The [upstream license](provenance/Diamond_Machine_Parts.LICENSE) and credits travel with the data. We used `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We changed the tooth cuts and body, added hydrogen at cut bonds and calculated responses. See the [catalog](provenance/catalog.json) and [object list](provenance/objects.csv). The test checks a numerical drawing under a specified contact approximation. It does not establish stability, manufacturing feasibility or the efficiency of a moving gear.
