# AtomPile Bevel Launch

How does a motor respond when its shaft can twist? Follow two gears and their nanotube bearings over the first 9 ps of driven motion. With finite torque on one end and a viscous load on the other, **9,110 of 10,092 sites** move independently. Each trajectory begins at nominal speed. The time checkpoints include **{{VECTORS}} atomic force vectors** evaluated by LAMMPS with AIREBO.

{{COUNTS}}

## What the motor measured

For program 59 at 0.1 fs without heating, the shaft end and rim rotated in opposite directions at 5 of the 18 readings in each direction. The mean absolute speed difference was 1.615 times the target speed. The end controller hit a torque limit at 33 of 36 readings. Across the two paired mountings, doubling the gain changed only one of 72 commands. The [per-direction results](https://github.com/NTitterton/atompile/blob/main/docs/bevel-launch.md#why-the-gain-hardly-mattered-at-launch) include the rigid comparison. Warm starts give substantially larger energy residuals and should be analyzed separately.

## Read the trajectories

```python
import numpy as np
from datasets import load_dataset

def rows(name):
    return load_dataset("nicktitterton/atompile", name, revision="bevel-launch",
                        split="train", streaming=True)

runs = list(rows("runs"))
print(runs[0]["run"], runs[0]["samples"])
z = np.array([site["number"] for site in rows("sites")])
for state in rows("frames"):
    x = np.asarray(state["positions_angstrom"]).reshape(-1, 3)
    v = np.asarray(state["velocities_angstrom_ps"]).reshape(-1, 3)
    f = np.asarray(state["forces_ev_a"]).reshape(-1, 3)
    assert x.shape == v.shape == f.shape == (len(z), 3)
    print(state["run"], state["time_ps"], state["energy_ev"], f.sum(axis=0))
    break
```

- The six `heat` runs are 1 ps Langevin preparations at a target of 300 K. Each of three mountings gets two seeds. The 40 `drive` runs cross five program numbers, two directions and four preparations. `coarse` and `refined` begin at a relaxed geometry using 0.2 and 0.1 fs respectively. `warm-a` and `warm-b` add the requested rotation to the velocities from heating at 0.2 fs. The heat bath is off during the drive.
- Use `runs` for conditions, names and zero-based offsets into `steps` and `frames`. Each trajectory includes its initial state. Match heat to drive by assembly and seed. At the transition the positions agree, velocities differ and the energy ledger restarts. A program index specifies one mounting and one controller in the [bounded control study](provenance/bevel-control.json).
- `frames` contains a complete state every 0.25 ps. Arrays contain x, y and z consecutively for each site in the original drawing order. `energy_ev` here is potential energy only. Forces on the fixed sites and both end groups include all interatomic interactions and exclude external constraint forces, motor torque and viscous load. `evidence` preserves the run metadata and restart history.
- `steps` contains time, end angles, rates in radians per ps, torque, stored energy, accumulated work and mesh reaction at **every** integration step. `command_ev` is the motor torque in eV per radian for the next step. The terminal command is unused. `drive_torque_ev` and `output_torque_ev` are the interaction moments summed over the two end groups. The shaft orientations are changes from the initial angle. Rim angles refer to the separately relaxed geometry. Compare velocities using their signed target. `mesh_nn` is the magnitude of the resultant force on the output gear and its tube together.
- `sites` gives elements, reference coordinates, component names and constraints. `motor` and `load` mark the 435 atoms at each shaft end that rotate together. The `rim` mask marks the sites for measuring tooth speed. `bonds` holds undirected drawing edges. `relaxations` gives the raw and minimized structures with their forces and an alternating sequence of energy and free force norm at each optimizer evaluation.

All records use one drawing and one common starting angle. The single `train` split is intended for analysis and model development. Consecutive samples, shared preparations and the two numerical resolutions are closely related. Use new machines for independent evaluation. Each drive covers just **one quarter of a pitch** at the requested speed. Kinetic or elastic energy can supply part of the measured load work. These trajectories cannot establish sustained efficiency, material stability or experimental performance.

[Measurement plan](provenance/plan.json) · [Force audit](provenance/bevel-launch-replay.json) · [Analysis](provenance/outcomes.json) · [Implementation](https://github.com/NTitterton/atompile/blob/main/docs/bevel-launch.md)

Derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), file `spur gears/90_deg_spur_gear_sing_sup.mmp`, SHA-256 `{{SOURCE}}`. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Source catalog](provenance/catalog.json) · [Objects](provenance/objects.csv)
