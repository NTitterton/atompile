# AtomPile One Tooth

A 16-tooth gear has a good cut at every position when each change is tested on its own. Once those cuts sit next to one another the gear may have a new weakness. **Which tooth would you change?** Keep the gear or replace one cut. Choose before looking at the measured response of the combined gear.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/one-tooth.md) · [CPU walkthrough](https://github.com/NTitterton/atompile/blob/main/docs/repair-tables.md) · [Scoring report](provenance/results.json) · [Adapters](https://huggingface.co/nicktitterton/nanollm/tree/tooth-repairers)

{{COUNTS}}

## Read the input

```python
from datasets import load_dataset

obs = load_dataset("nicktitterton/atompile", "games", revision="one-tooth",
                   split="train", streaming=True)
first = next(iter(obs))
print(first["draft"], first["loads"])
print(first["ranked"])
assert len(first["costs"]) == 49
```

Every row of `games` gives a draft, eight alternating signed output loads, and measured input torque errors for the draft and the 48 ways to change one tooth on it. Rank the four cuts at each position by increasing mean cost, breaking ties by the physical digit. The **independent gear** uses rank zero at every position. Its neighbors can be different from those of the draft.

Action 0 retains the independent gear. Actions 1 through 48 choose tooth `(action - 1) // 3` and replace it with rank `1 + (action - 1) % 3`. Seek the smallest **worst** cost over all eight loads. The two players use the same ranked prompt. Only the guided player gets a starting score from the full precision additive estimate.

**Public practice release, work in progress.** The guided self-play correction had lowered worst-load cost by 54.22 (pN nm)² relative to the additive estimate during training. One training installation accounted for about 94% of that saving. On 480 held-out requests it raised cost by 92.41 on average, winning 89, tying 39 and losing 352 paired comparisons. The additive estimate improved the unchanged gear 403 times. Guided self-play improved it 303 times after averaging the three seed costs on each request. The assigned 49 drawings and the 49 eligible answers had no overlap on any test request.

## Open the outcomes after committing a choice

- `repairs` has all 49 actions in order for each request. Read `id` within each split. `word` gives the sixteen physical digits. `visible` marks drawings also in the input set. `illegal` denotes an imbalance. `best` marks the first minimum of worst cost.
- `measured` and `additive` are eight integer sums in (0.001 pN nm)², including the imbalance penalty. Divide by 256 million for training or 512 million for test. Missing angles incur 6,000² per angle in (pN nm)², large finite errors clip at 3,000 and imbalance adds 6,000² to the mean. The additive estimate can be optimistic. `missed` and `clipped` give counts by load.
- `decisions` has one split for each training strategy. Each contains the base predictions and all three seeds of each trained role. The data include the eight or 64 adapted logits per player and all 72 base logits. Use the [decoder](https://github.com/NTitterton/atompile/blob/main/src/atompile/one_tooth_actions.py) to check them against the actions.
- `rotors`, `edits` and `layouts` give stock geometry, edits and related drawings. `excluded` lists unbalanced designs. The separate [Tooth Combinations](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-combinations) edition contains the underlying angular tables for other multi-tooth edits.

The studies share their 1,024 training and 480 test requests. The test set has just four held-out displacements across eight registers and fifteen correlated load bands, with two angular phases per band. Keep each placement together. Consider published outcomes, model choices and sibling experiments when guarding against leakage. For new evaluations use new displacements and families.

## Source and limits

These are simulations derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The [upstream license](provenance/Diamond_Machine_Parts.LICENSE) and credits travel with the data. We used `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We changed the tooth cuts and body, added hydrogen at cut bonds and calculated responses. See the [catalog](provenance/catalog.json) and [object list](provenance/objects.csv). The test checks a numerical drawing under a specified contact approximation. It does not establish stability, manufacturing feasibility or the efficiency of a moving gear.
