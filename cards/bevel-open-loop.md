# AtomPile Bevel Open Loop

What happens to a pair of flexible gears if the motor keeps applying the same torque? What if it replays commands from another simulation? These six histories of a 10,092-site hydrocarbon gear assembly use the same starting configuration and speed as [Bevel Pitch](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-pitch). The system evolves under AIREBO with a viscous output brake and no heat bath.

**The choice of timestep changed which motor tracked its target better.** At 0.1 fs, mean absolute output error over both directions was 0.26267 for constant torque and 0.25197 for instantaneous feedback. At 0.2 fs the errors were 0.26255 and 0.28282. Replaying the two reverse command histories from 24.5 ps lowered error under both integration settings when using the commands recorded at 0.1 fs. This is a test of one initial condition. [Detailed results](https://github.com/NTitterton/atompile/blob/main/docs/bevel-open-loop.md#which-drive-tracked-the-target)

{{COUNTS}}

## Read the signed output travel

```python
from collections import defaultdict
from statistics import fmean
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "intervals",
                    revision="bevel-open-loop", split="train", streaming=True)
by_run = defaultdict(list)
for r in rows:
    if r["scheduled"]:
        by_run[r["run"]].append(abs(r["output"] - 1))
for name, values in by_run.items():
    print(name, len(values), fmean(values))
```

For each `constant` run use all 72 intervals. The torque is 1.25 times the signed nominal load (±810 pN nm), matching the initial command of both feedback controllers. Both directions are represented at steps of 0.1 and 0.2 fs. The first opportunity to change the command was at 0.5 ps.

For each `crossed` run use only the 23 scheduled intervals, starting at 24.5 ps. The motor follows the original instantaneous feedback history in reverse until then. It switches to the other timestep’s recorded torque sequence and follows it to 36 ps without reading any new speeds. Pair with the two reverse instantaneous histories in Bevel Pitch to recover the original and exchanged commands on each of two histories. The state up to the switch and the integration step vary together.

- `runs` gives `parent_run` and, for the two exchanges, `donor_run` in Bevel Pitch. `inherited_blocks` counts copied quarter-picosecond blocks after the initial frame. `switch_ps` is the first decision allowed to change. `original_torque_ev` holds the parent command at that time for checksum verification. The parent feedback law used `reference_gain`. An unheated simulation has a null thermostat seed.
- `intervals` lists the readings, commands and following outcomes. All rates and travel are relative to signed targets. `instant` and `average` describe the input shaft at the command time. `average` is the mean over the preceding 0.5 ps and starts at one. `command` is applied torque divided by signed nominal load. `drive`, `output` and their rim counterparts describe travel over the **next** 0.5 ps. Values of one mean on target. A negative value means motion against the requested direction. Never use these later outcomes to predict the same row’s torque.
- `steps` includes every step, with positions of the two shafts in radians, rates in radians per ps, torques in eV per radian, reaction magnitudes in nN and energies in eV. Each command acts after its timestamp. At 36 ps we store the previous command again for convenience. That final value never acts.
- `frames` holds positions in Å, velocities in Å/ps and forces in eV/Å, including {{VECTORS}} force vectors. Reshape each array to (10092, 3). Forces include constrained sites and exclude external forces. The restart metadata is in `evidence`. `sites` and `bonds` identify the drawing, anchors and speed probes. `relaxations` records the optimization of the single starting installation.

All tables use one `train` split. The 1,620,006 samples include 363,756 inherited samples. We integrated 1,256,250 additional steps, including the checks of the original motion through each switch. Treat the histories here, in Bevel Pitch and in [Bevel Launch](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-launch) as related. The exchange time was chosen after seeing the original signals. Replaying future commands requires a recorded schedule. This study covers only one nominal pitch period, starting at speed. It cannot establish steady operation, lifetime or convergence.

[Study plan](provenance/plan.json) · [Independent forces](provenance/bevel-open-loop-replay.json) · [Measured results](provenance/outcomes.json) · [Reproduction](https://github.com/NTitterton/atompile/blob/main/docs/bevel-open-loop.md#reconstruct-an-interval)

Derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), file `spur gears/90_deg_spur_gear_sing_sup.mmp`, SHA-256 `{{SOURCE}}`. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Source catalog](provenance/catalog.json) · [Objects](provenance/objects.csv)
