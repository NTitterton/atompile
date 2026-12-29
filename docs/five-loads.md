# How much torque can a lighter gear pair deliver?

Choose one of twelve gear pairs and a brake setting. Keep the same pair, mounting and setting for every required start. Report the **lowest time-averaged torque delivered to the brake** over those starts. Try to raise this floor while keeping both the mass and outer dimensions within budget.

Five Loads is a [benchmark practice task](../project-design.md#what-belongs-in-the-benchmark). The machines, settings and grading code are public. Use fresh shapes and installations to evaluate a model. The [Rebuild](rebuild.md) training and test games use their own rules.

## Which parts count?

The moving mass includes both gears and every hydrogen cap. The mounting fixture and motor are external. The size check uses the outer bounds swept by **atom centers** over a full revolution of each rigid gear. It excludes atomic radii and clearance for any external housing. Both the assembly and the individual diameters must fit. Use the full values in the [lineup](../reports/five-loads-plan.json) for comparisons.

| Budget | Maximum moving mass | Swept box, nm | Shaft-centered diameters, nm | Eligible pairs |
| --- | ---: | --- | --- | ---: |
| Shims | 136,335.168 Da | 16.9704 × 10.8515 × 4.8444 | 6.7892 and 10.8515 | 11 |
| 90% of Shims | 122,701.6512 Da | Same | Same | 10 |

All use Tom Moore’s S8 driver. The intact H16 follower makes the pair 141,525.280 Da and exceeds the size limit. It runs as a control, outside both budgets. The [Shims](shims.md) reference uses H16 tooth mask 963. Ten more shapes keep its teeth, hub and outer dimensions.

- `ring` and `selected` are the [first regular and varied openings](body-cuts.md).
- `spring-ring` and `spring-varied` use the [spring model](body-response.md) to rank the same two families of openings.
- `fixed` and `updated` are the [six bodies cut site by site](body-topology.md). Each has three seeds.

At this mounting all edits to the central body stay outside the contact cutoff of the driver. In this rigid calculation they can affect motion through the follower’s moment of inertia. They cannot change how a spoke bends. The independent test of retaining 80% of the reference torsional stiffness gets its own result. It gives no motion credit. Even passing both tests would leave strength, recovery, operation under elastic deformation and durability open.

## Which starts must pass?

Use the Shims E mounting with 8.15 nm axis spacing, −0.575 nm axial offset and register 5. Test all eight starting teeth in both directions, first in motion and then from rest. The brake is viscous. Its five settings are **650, 787.5, 925, 1,062.5 and 1,200 pN nm** at the nominal output speed of one revolution per 672 ps. A slower output delivers less torque.

| Service | Motor | Required starts per load and timestep |
| --- | --- | ---: |
| Prescribed speed | One driver pitch per 42 ps, including a ramp from rest when requested | 32 |
| Steady torque | Half the signed nominal load at the input, both speeds free | 32 |
| Both | Same drawing and same load under each of the two motors | 64 |

Run for 16 pitches of commanded input motion or the corresponding 672 ps on the steady motor. A speed ramp from rest adds 21 ps. Use the [existing launch checks](two-drives.md#what-counts-as-a-win) including the 8 nN support limit. Allow at most **80 eV of input per launch**, counted as positive motor work plus any net decrease of stored mechanical energy. For scale, one uniform output turn against the largest nominal setting dissipates 47.1 eV. Prescribed speed has no peak motor torque limit. The two services answer different questions.

## How is a score earned?

1. Repeat each start with maximum integration steps of 5 fs and 1.25 fs. Require both to pass. No early termination or failed start can earn a torque score.
2. For each load with every required start passing, take the lowest [mean resisting torque](brake.md#recovering-torque-from-stored-results) across all starts and both step sizes. Count motion in the intended direction as positive. This measures mean torque over a finite run. It gives no lower bound on instantaneous torque.
3. Among eligible pairs and these five loads, take the highest such value. Ties prefer lower pair mass, then earlier entry in the lineup, then lower nominal load. Do not interpolate or presume that passing a load implies passing every lower load. If no entry qualifies, report **no qualifying entry**.

For diagnosis also report the number of common passes. For each start use the lower of its two mean torques if both pass and zero otherwise. Average over all required starts at a single load. A high average cannot replace a missing qualification. Keep differences between timesteps and input budget failures visible. Report power and work separately as speed variations can raise both.

## What was fixed before the runs?

The [rules](../configs/five-loads.json), [runner](../src/nanollm/workshop/five_loads.py), [scorer](../src/atompile/five_loads.py) and [lineup](../reports/five-loads-plan.json) fix 7,680 physical starts. The [earlier three-body comparison](body-cuts.md#two-mechanical-checks) already scheduled 384 of these at 925 pN nm. Reuse those records, including any failures, and launch the 7,296 remaining starts. The earlier measurements are common data between studies.

Before grading, check the entire grid and replay two prespecified starts for each pair, load and timestep in a fresh process. Use the forward moving speed start on tooth 0 and the reverse steady-torque start from rest on tooth 7. That gives 240 replays. Require exact agreement on the same build and keep the original results. These repeats test reproducibility on one host.

From a checkout with the [native kernels](../AGENTS.md#which-native-code-do-i-need), verify the lineup or run the two new panels. The motion commands can resume from checked groups in `runs/five-loads/`. Pass `--verify` on a motion command to check all the existing groups without launching another simulation. Keep at least the chosen disk reserve free.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seal=e0e188b217c456f534359af284c4f7939e6f73307d3a6f669fb3ba3eb56ade42
python scripts/workshop/five_loads.py plan --verify
python scripts/workshop/five_loads.py 5fs --workers 2 --seal "$seal"
python scripts/workshop/five_loads.py 1.25fs --workers 2 --seal "$seal"
```

The lineup pins the atom numbers, coordinates, bonds and source files. It uses exact comparisons for these launches on one build. If a different platform gives a different plan, preserve that difference and use a new run directory. See the [license for the original drawings](../third_party/Diamond_Machine_Parts.LICENSE).
