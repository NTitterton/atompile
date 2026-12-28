# AtomPile Fixed Torque

Can the fixed transmission selected after GPT-OSS self-play still turn when the motor provides constant torque? These 2,976 simulations use the same gears and installation errors as [Fixed Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-gears). Here both shafts can accelerate freely. Apply half the signed nominal load as input torque. A viscous brake acts on the output. [Test plan](provenance/fixed-torque.json) · [Measured comparisons](provenance/effects.json) · [Analysis and limits](https://github.com/NTitterton/atompile/blob/main/docs/fixed-torque.md)

{{COUNTS}}

**[Recover atomic motion in ASE](https://github.com/NTitterton/atompile/blob/main/docs/fixed-torque.md#replay-a-launch-as-atoms)** by pairing these tables with the `rotors`, `sites` and `bonds` tables of Fixed Gears. The reader reconstructs 15,792 positions and velocities at each sampled time. These rigid motions supply no individual atomic force labels.

## What happened to the fixed designs?

The self-play mounting passed all four starts on **10 of 192 installations**. The best original mounting passed 13 and the rule passed nine. The paired 90% interval for self-play minus original runs from −5.21 to +2.08 percentage points. The earlier prescribed-speed result was 149 versus 124 on these same installations. The operating conditions change which designs look robust.

Counting starts separately gives 342 of 768 for self-play and 375 for the original. The tight clearance check failed on 336 versus 99 starts. Peak support force exceeded 8 nN on 290 versus 360. These failures can overlap. All 2,304 primary runs finished. Among the 249 starts both designs passed, each delivered over 99% of the energy it drew to the idealized brake. A high fraction on shared successes says little about the chance of passing all four starts.

Changing the maximum timestep from 5 to 2.5 fs on the first 24 installations changed 29 of 288 pass decisions across the three mountings. Tripling the duration on the first 32 changed 57 of 384. Self-play and original still passed every start on three installations each in both repeats.

## Compare all four starts

```python
from collections import Counter
from datasets import load_dataset

panels = load_dataset("nicktitterton/atompile", "panels",
                      revision="fixed-torque", split="test", streaming=True)
total, complete = Counter(), Counter()
for row in panels:
    if row["id"].startswith("test."):
        total[row["design"]] += 1
        complete[row["design"]] += row["passed"] == 4
for design, n in total.items():
    assert n == 192
    print(design, complete[design], n)
```

Each design uses an intact eight-tooth driver and a sixteen-tooth follower with cut 059. `trained` was selected from the final machines of one 120B self-play run. `original` was selected from the six starting machines. `rule` is one particular starting machine, with 81.6 Å separation, −4 Å axial offset and tooth register zero. All three mountings were chosen before either test.

- `panels` has one row per installation and mounting. The installation gives the starting tooth and five normalized errors with physical ranges in [the configuration](provenance/rivals.json). Join to the Fixed Gears panel by `id` and membership of `design` in its `labels`.
- `measurements` adds `case`. Each pair of gears starts from rest and at speed in both directions. `throughput` is signed output travel divided by target travel over elapsed time. `late_throughput` uses the second half. `delivery_fraction` divides load work by positive input work plus depleted stored energy. `credit` instead divides load work by the ideal work over the requested time, caps at one and assigns zero on failure. Multiple checks can fail together. A pair that could not seat has no trajectory.
- `motion` gives retained samples in [integration order](https://github.com/NTitterton/atompile/blob/main/src/nanollm/transmission/torque.py). Read `samples` rows starting at zero-based `motion_start`. Samples include the first, middle and final states, roughly quarter-pitch intervals, and extrema of speed, phase error, contact reaction and clearance. Use `time_ps` to account for unequal sample spacing. The two contact torques exclude motor torque and viscous drag.
- `evaluations` retains the original record with its checksum for each installation. The [reader](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/pack_torque.py) verifies each table and rebuilds the comparison with the parent measurements.

All four tables use the test split. `test.` IDs cover 192 installations at a maximum step of 5 fs and a target of one output revolution. `refine.` repeats the first 24 at 2.5 fs. `endurance.` repeats the first 32 for three times the duration at 5 fs. These repetitions share disturbances. Do not treat them as additional independent installations or use them to select a new design and report test performance on the same rows.

Distances are in Å, time in ps, nominal torque in pN nm, contact torques in eV per radian, force components in eV/Å, peak reaction in nN, and work and energy in eV. Angles are in radians except for phase error in teeth and travel in turns. The rotors are rigid and the shaft centers are fixed. A high delivery fraction does not measure losses inside a real motor. Cold starts and pass criteria differ from the prescribed-speed study.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). The simulations use modified parts with hydrogen caps. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Sources](provenance/objects.csv)
