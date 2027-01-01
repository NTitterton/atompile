# AtomPile Split Tolerance

**Work in progress.** Can a change to the carbon supports keep more starts working when the shafts move closer together or farther apart? Compare a 121,984.124 Da gear pair with its 121,998.151 Da parent under the same motor and brake.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/split-mount.md) · [Reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/split_tolerance.py) · [Protocol](provenance/rules-split-mount.json) · [Measurements](provenance/split-mount.json)

With startup feedback, 30 of the split wheel’s 32 starts worked at all three spacings on both grids. Its parent kept 28. The split wheel gained four and lost two. The wheels tied at 30 if scored only at 5 fs. At 1.25 fs the split wheel led 31 to 28. Applying full torque immediately at 80.5 Å left both wheels with the same 16 starts and no opening that worked in both directions.

## Count working starts

```python
from datasets import load_dataset

data = load_dataset(
    "nicktitterton/atompile", "tolerance",
    revision="split-tolerance", split="confirmation", streaming=True,
)
counts = {}
for row in data:
    wheel = row["drawing"]
    assert row["complete"] == (row["minus"] and row["chosen"] and row["plus"])
    counts[wheel] = counts.get(wheel, 0) + int(row["complete"])
print(counts)
```

The rows pair both time steps for a given signed start. `minus`, `chosen` and `plus` use feedback at 80.25, 80.50 and 80.75 Å. The separate `step` column uses full torque immediately at 80.50 Å. All starts use a −5.75 Å axial offset and a brake nominally rated at 1,070 pN nm. An accepted launch has to pass three consecutive 672 ps intervals at both 5 fs and 1.25 fs.

## Trace a launch

Follow `drawing`, `position` and `direction` into `matched`. The `panel` field selects the profile. Use `coarse_id` and `fine_id` to join against `id` in `starts`, `trials`, `signals` and `intervals`. The launch table gives commanded settings before measurement. The trial contains the solved release pose. The three windows are consecutive drive intervals on one launch. The signal samples cover controller observations during startup. They do not describe the position of every atom at each step.

The `rotors` table stores three parts using atomic numbers, positions in Å and zero-based bond endpoints. With the [example](https://github.com/NTitterton/atompile/blob/main/docs/split-mount.md#replay-a-drive-at-three-spacings) you can place them at release and replay one drive in the rigid simulation. The `plans` table contains answers. Keep it out of model inputs.

This comparison reuses 128 nominal launches from [Split Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-gears), including the parent launches in [Light Machines](https://huggingface.co/datasets/nicktitterton/atompile/tree/light-machines). Keep the whole family together for train and test splits. These simulations assume rigid gears and fixed shafts. The results cannot establish dynamic bending, fatigue life or operation of physical machines.

## Tables

{{COUNTS}}

## Credits

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Interior edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
