# AtomPile Rim Replays

**Work in progress.** How does a carbon gear change as a model chooses its 16 tooth shapes in pairs? These tables cover [Eight Moves](https://github.com/NTitterton/atompile/blob/main/docs/eight-moves.md) on 120 starting wheels, with 960 full episodes and 7,680 decisions. Each of the eight players receives the same schedule. The physical scores are hidden during play.

[Read a wheel](https://github.com/NTitterton/atompile/blob/main/docs/rim-replays.md) · [Protocol](provenance/rules-eight-moves.json) · [Scores](provenance/eight-results.json) · [Direct trials](provenance/eight-finals.json)

On the two fine grids the self-play designer improved 114 of 120 rims. The local rule won 76 of the 120 head-to-head comparisons. Selecting the strongest final wheel per method and checking contacts directly gave 80 passing starts for self-play, 75 for the local rule and 81 for the unmodified reference, out of 128 starts at five loads.

## Try one episode

```python
from itertools import islice
from datasets import load_dataset

data = load_dataset(
    "nicktitterton/atompile", "turns", revision="rim-replays",
    split="paths", streaming=True,
)
for row in islice(data, 8):
    print(row["step"], row["visible"], row["answer"], row["after"])
```

For blind play use only `problems/blind`. A visible question replaces the next two tooth sites with X and Y. An answer is an ordered pair of digits from 0 to 3. An edit may keep the previous shape at either site. Preserve leading zeros. The independent control views the original wheel with two sites hidden at each step and still installs all previous answers.

Group a trajectory by player and starting index. Match `model_group` and `index` to recover the candidate prompts and raw float32 scores. Null model groups identify rules. Match `after` to the exact 16-digit `drawing` to retrieve a field measurement. Use `scores/terminal` for the two finer grids and `launches` for direct contact tests. The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/rim_replays.py) can recheck all decisions and scores on CPU without a checkpoint.

Scores include zero for misses. Balance rejections have no motion row. The coarse estimates use a 20 fs step. The final score counts each of 128 starts only if all five brakes pass at both 5 and 1.25 fs. The stored energy sums use microelectronvolts. A wheel can recur in multiple episodes. Group its rotations, alternative steps and historical occurrences when forming splits. The Uniform control reuses 1,280 earlier direct trials. Short simulated rotations of rigid parts do not demonstrate manufacture or useful service life.

## Tables

{{COUNTS}}

## Credits

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). New cuts at the teeth and core include added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
