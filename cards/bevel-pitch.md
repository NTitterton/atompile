# AtomPile Bevel Pitch

Does averaging the speed over the previous motor interval improve transmission through a flexible pair of gears? Follow a single assembly over **36 ps**, the time it would take to advance one tooth at the requested speed. Both controllers begin with identical motion. One samples input shaft speed at the instant of each update. The other divides angular travel by the duration of the last interval. Only the input end supplies feedback.

{{COUNTS}}

## What happened over 36 ps?

At 0.1 fs the mean absolute output error fell from 0.230 to 0.194 forward and rose from 0.274 to 0.353 in reverse with the averaged input. Across directions this increased error by 0.0218. At 0.2 fs the combined difference changed sign (−0.0085). The choice of timestep mattered most for instantaneous feedback in reverse. One simulation does not establish a general advantage for either controller.

Over the two 0.1 fs histories, averaging increased the sum of positive motor work from 9.29 to 48.74 eV. Work reaching the brake fell from 6.55 to 6.06 eV. Both controllers spent over 95% of the intervals at a torque limit. The independent force check covered all 1,160 snapshots, with a maximum component discrepancy of 2.04 × 10⁻¹⁰ eV/Å.

## Compare the signed speeds

```python
from collections import defaultdict
from statistics import fmean
from datasets import load_dataset

def rows(table):
    return load_dataset("nicktitterton/atompile", table,
                        revision="bevel-pitch", split="train", streaming=True)

errors = defaultdict(list)
for sample in rows("intervals"):
    errors[sample["run"]].append(abs(1 - sample["output"]))
for run in rows("runs"):
    key = run["run"]
    assert len(errors[key]) == 72
    print(key, run["step_fs"], run["load_pn_nm"], fmean(errors[key]))
```

- `runs` identifies eight histories of program 59. Cross the two speed measurements, both signs of the 810 pN nm nominal load, and integration steps of 0.1 and 0.2 fs. All start at speed from the same relaxed mounting, without heating. Use `frame_start` and `sample_start` as zero-based offsets. The first 9 ps of each instantaneous run are the same measurements as in [Bevel Launch](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-launch).
- `intervals` has 72 decisions per trajectory. At `time_ps`, `instant` and `average` are the two candidate input readings divided by the signed target speed. The first average is one by convention. `command` is the ratio of requested torque to signed nominal load. The four columns `drive`, `output`, `drive_rim` and `output_rim` describe angular travel over the **following** 0.5 ps relative to target travel. One means on target and a negative value means travel in the wrong direction. Keep those outcomes, work and peak force out of controller inputs.
- `steps` includes the initial state and every scalar integration sample. Angles are in radians, rates in radians per ps, torques in eV per radian, work and energies in eV. Each command applies to the next step. The final command is unused. `mesh_nn` is the magnitude of the reaction on the output gear and its tube together.
- `frames` holds 10,092 positions, velocities and forces every 0.25 ps, including {{VECTORS}} force vectors in all. Reshape each array to (10092, 3) in site order. Energies here are potential energies. AIREBO forces include the interactions at the constrained sites and exclude external forces. `evidence` records the restart chain. `sites` and `bonds` give the drawing, constraints and speed masks. `relaxations` retains the original and minimized positions and forces with the optimization history.

The single `train` split is for analysis and model development. All rows share one geometry and closely related histories. The comparison follows inspection of the shorter runs. A nominal pitch of time does not ensure the output advanced a tooth. Energy supplied by the initial motion or stored strain can reach the load. Avoid steady-state efficiency or lifetime claims from these traces.

[Study plan](provenance/plan.json) · [Force audit](provenance/bevel-pitch-replay.json) · [Measured comparison](provenance/outcomes.json) · [Implementation](https://github.com/NTitterton/atompile/blob/main/docs/bevel-launch.md#can-an-average-speed-reading-help)

Derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), file `spur gears/90_deg_spur_gear_sing_sup.mmp`, SHA-256 `{{SOURCE}}`. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Source catalog](provenance/catalog.json) · [Objects](provenance/objects.csv)
