# AtomPile Fixed Gears

Can a physical gear pair kept after GPT-OSS-120B self-play work under new loads without further edits? These tables contain the drawings and measurements for [the fixed-machine comparison](https://github.com/NTitterton/atompile/blob/main/docs/permanent.md). The design is frozen before the test installations are drawn into the simulator. All results come from a rigid, prescribed-speed simulation. They cannot establish stability or manufacturing feasibility.

**The self-play machine passed all four starts in 149 of 192 installations.** The best starting machine did so in 124. Both used the same teeth. The [preselected comparison](provenance/results.json) gave the self-play machine a score advantage of 0.1130, with a paired 90% interval of 0.0872 to 0.1378. Over the 626 launches both passed it delivered 68.90% of supplied energy to the load, up from 62.08%. Supplied energy fell by 11.8% and work at the load fell by 2.1%. This study compares two complete searches. [Separate controls](https://github.com/NTitterton/atompile/blob/main/docs/controls.md) test whether updating the designer helped the search.

A nine-setting mounting search around the self-play design raised complete passes to 162. Among starts shared with the unadjusted design, the adjusted one needed more energy per unit of load work. Use the two unadjusted winners for the primary comparison.

## What the labels mean

- `trained` is the validation winner among the twelve final machines from [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs). `first` limits that choice to the first six lanes, one from each starting design.
- `original` is the validation winner among the six starting designs. `rule` always uses starting design 5, with the intact driver and cut 059 on the output.
- `_adjusted` keeps the cuts and register and selects a mounting from up to nine neighbors on another set of 24 installations. Credit this change to local search.
- `_intact` restores the original teeth without changing the selected mounting. Use these controls to separate the effects of the tooth cut and mounting.

Physical settings shared by multiple methods get one set of measurements and all the matching `labels`. Filter by membership in this list. On the two validation panels each label also includes the zero-based candidate number **within the group**, after the slash. That number can differ from the physical candidate ID.

```python
from datasets import load_dataset
from statistics import fmean

rows = load_dataset("nicktitterton/atompile", "panels", revision="fixed-gears",
                    split="test", streaming=True)
shared = {}
for row in rows:
    if row["id"].startswith("test."):
        for label in row["labels"]:
            shared.setdefault(row["id"], {})[label] = row
assert len(shared) == 192
for label in ("trained", "original", "rule", "trained_adjusted"):
    chosen = [z[label] for z in shared.values()]
    print(label, chosen[0]["build"], fmean(z["score"] for z in chosen))
```

## Which tests are independent?

Use the `validation` split only for selecting designs. `nominate` and `adjust` each have 24 fresh installations. In `test`, the `test.` prefix is the primary panel of 192 installations at a nominal 5 fs timestep for one output turn. `refine.` repeats its first 24 at 2.5 fs, and `endurance.` repeats the first 32 for three turns. `challenge.` uses 48 separate installations chosen by the [Rivals testers](https://github.com/NTitterton/atompile/blob/main/docs/rivals.md). Keep each installation and its repeats together. The `train` split contains only part geometry, with no outcome labels.

Join `panels` and `measurements` on `id` and `candidate`. Each machine faces four trials, forward and reverse at speed and from rest. Score is half the mean plus half the minimum of the four credited work fractions, with zero for any failed trial. One `evaluations` row per installation stores the full JSON record for replay. The [archive reader](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/fixed_gears.py) reconstructs the choices, measurements and paired comparisons.

{{COUNTS}}

## Build one of the machines

Download [the trained machine](requests/trained.json) or [the adjusted version](requests/trained_adjusted.json). These are sample requests at 925 pN nm, 42 ps per tooth, zero installation errors and unit interaction scale. Run `nanollm repair out --request trained.json` from the [project](https://github.com/NTitterton/atompile) to simulate the trained machine and write the seated poses. A nominal request is separate from the randomized tests.

`rotors`, `sites` and `bonds` include all 88 rotor drawings indexed by gear and cut, in local coordinates with zero-based site numbers. The `build` field uses Å for shaft spacing and axial offset, and an integer follower tooth register. The installation vector uses normalized errors and a starting tooth. In `measurements` the settings already include the installation errors. Positions use Å, time ps, energy eV, load pN nm and reaction nN.

Drawings use Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). Modified parts include removed carbon rows and new hydrogen caps. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Sources](provenance/objects.csv)
