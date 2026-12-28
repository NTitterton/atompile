# AtomPile Two Drives

Can the same rigid S8–H16 hydrocarbon gear pair work in both directions, from rest and in motion, with two different motors? This dataset records **111,104 simulated starts**. It includes the two original atomic graphs, every attempted row cut, the losing machines, all eight launch outcomes for each assignment, and the original measurement receipts.

[Experiment](https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md) · [GPT-OSS-120B selector](https://huggingface.co/nicktitterton/nanollm/tree/drive-selector) · [Run a machine](https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md#change-the-teeth-or-mounting) · [Train against an opponent](https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md#play-against-an-installation-tester)

{{COUNTS}}

## What was compared?

The starting pool contains 24 final designs from two GPT-OSS-120B self-play runs. Three mechanical searches received the same proposed mountings and budgets. New tried 143 additional shapes on each rotor. Catalog used only the 44 original shapes. Mount kept the parent teeth. All three then adjusted their survivors' shaft positions and tooth register. The search did not update the model. A [separate fit](https://github.com/NTitterton/atompile/blob/main/docs/drive-selector.md) uses the training measurements to teach GPT-OSS to choose among complete machines.

An installation has a starting tooth, two shaft errors, pitch period, load magnitude and contact scale. A complete installation must pass **all eight launches**. Run forward and backward, starting in motion and from rest, with prescribed speed and with steady torque. The torque is half the signed load. It lets the shafts accelerate and tests whether the output keeps up. The speed-controlled test ramps the input on cold starts. Keep both the mounting and the teeth fixed across launches.

## What worked on new installations?

The new tooth choice passed all eight starts on **13 of 192 installations**. The catalog choice passed on 9. Four sites passed for both. Nine favored New and five favored Catalog. The difference of **+2.08 percentage points** had a paired 90% interval from −1.04 to +5.21. This comparison does not establish a reliable gain from the additional shapes.

| Machine | All eight / 192 | Speed starts / 768 | Torque starts / 768 | Joint score |
| --- | ---: | ---: | ---: | ---: |
| New | 13 | 653 | 343 | 0.3581 |
| Catalog | 9 | 722 | 320 | 0.3626 |
| Mount | 15 | 693 | 332 | 0.3727 |
| Original parent of New | 17 | 653 | 370 | 0.3773 |

The parent was a separate control. At its original mounting, cutting the teeth alone reduced its complete count from 17 to 2. Moving the shafts alone gave 11. View [all nine designs and energy measurements](https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md#did-the-additional-tooth-choices-help) or read the [report](provenance/results.json). The smaller-step and longer-travel repeats reuse test sites.

## Choose a split

| Split | Contents | Use |
| --- | --- | --- |
| `geometry` | Two intact graphs and all 1,024 masks on each rotor | Rebuild the two shapes and inspect the exact bond changes |
| `train` | 73,280 launches at up to 20 fs | Parent ranking, screening, confirmation and four rounds of mounting changes |
| `validation` | 19,968 launches on 32 fresh installations at up to 10 fs | Select machines from six pools |
| `test` | 13,824 main launches on 192 new installations at up to 5 fs, plus 4,032 repeated launches | Compare the nine fixed machines and evaluate the selector |

For the main test keep only `stage == "test"` within the `test` split. `refine` repeats the first 24 installations with a 2.5 fs step limit. `endurance` repeats the first 32 for 48 nominal pitches instead of 16. Pair by the number after the dot in the ID. Keep all starts, drives, designs and repeats of an installation together. The language model selects once per group of **four** consecutive installations. Preserve these groups when evaluating the model.

## Read a measurement

```python
from datasets import load_dataset

panels = load_dataset("nicktitterton/atompile", "panels",
                      revision="two-drives", split="test", streaming=True)
for row in panels:
    if row["id"] == "test.0000" and "new" in row["labels"]:
        print(row["build"], row["speed_passed"], row["torque_passed"], row["score"])
        break
```

- Within a stage, look up each search slot in `members`. Slots can share one physical `candidate`. The candidate number is local to the stage.
- In `panels`, join each `id` and `candidate` to eight `measurements`. Each records its drive, direction, initial speed condition, steps, work, status, pass decision and failed checks. A run that could not seat still counts. The two shaft offsets, load, pitch and scale in `installation` are [normalized](https://github.com/NTitterton/atompile/blob/main/configs/rivals.json). Launch measurements use Å, ps, pN nm, nN and eV.
- The joint score is half the all-eight indicator plus the number of passing starts divided by 16. `work_tiebreak` averages the product of the two drive credits for matching starts. This tie break never enters the selector reward.
- Use the ten-bit masks in `build` with `masks` and `rotors`. Follow the `canonical` field for duplicate cuts. Rejected cuts have a reason. For instance, follower cut ID 059 in the earlier model means mask **963** here. The [atom reader](https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md#recover-the-atom-graph) uses zero-based IDs in the intact graph.
- The `receipts` table stores checksummed compressed JSON. The [auditor](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/pack_drives.py) replays the assignments and recovers the selection and all the tables. We retain scalar extrema. The solver checked sampled torque contacts and stepwise energy and impulse accounting during integration. The table cannot recover the entire trajectory.

These comparisons use one gear family, one search seed and rigid rotors. They do not show that a cut will be stable after relaxation, that it can be manufactured or that a motor will reach the simulated work fraction.

The atomic geometries derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The source files are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). We removed surface rows, capped broken bonds with hydrogen, adjusted the shaft positions and simulated the assembly. Retain the [original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
