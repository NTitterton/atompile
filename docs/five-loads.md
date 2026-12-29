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

## How much torque did the lighter gears deliver?

**At prescribed speed, the best minimum mean brake torque was 1,141.392 pN nm under either mass limit.** At steady input torque no design passed every required start, so the combined service also had no qualifier. The [scores](../reports/five-loads.json) preserve the same requirement at each of the five settings. The top setting is the largest we tested. It is not a measured load limit.

The first row below gives the original score. The other rows show what happened in the unqualified events. The last column averages the lower of the two measured torques on a shared pass and counts a failure as zero. This diagnostic favors different machines.

| Drive | Mass limit | Pair and brake setting, pN nm | Passing both steps | Minimum mean, pN nm | Average including zeros, pN nm |
| --- | --- | --- | ---: | ---: | ---: |
| Speed | Either | Spring-ring at 1,200 | 32 / 32 | 1,141.392 | 1,176.930 |
| Torque | 100% | Reference at 1,200 | 26 / 32 | No qualifier | 907.024 |
| Torque | 90% | Updated 240319 at 1,200 | 25 / 32 | No qualifier | 873.949 |
| Both | 100% | Reference at 1,200 | 58 / 64 | No qualifier | 1,041.571 |
| Both | 90% | Updated 240319 at 1,200 | 57 / 64 | No qualifier | 1,025.494 |

All ten lighter pairs met the speed requirement at the highest setting. Their worst-start means span only **0.00679 pN nm**. For each pair, reversing from rest at tooth 0 gave the lowest value at both timesteps. The slightly higher number for spring-ring is a numerical ranking within this fixture. The 122,643.563 Da pair had a minimum shared power of 12.604 nW and needed at most 75.145 eV. The reference, 136,335.168 Da, reached 1,139.951 pN nm on the same score. Fixed 240318 achieved the largest average including zeros at 1,177.087 pN nm, also at the 1,200 setting.

## Does passing a heavier load imply passing the lighter ones?

**No.** For nine of the ten lightweight bodies, a single clearance failure at 925 pN nm cost the entire setting. It happened on the same cold reverse start at tooth 0 and repeated at the finer step. Only spring-ring passed all 32 at that setting. These ten designs have the same teeth. Differences in their interior can change the output inertia even when the contacting surfaces are identical.

| Nominal setting, pN nm | Pairs qualifying at speed, out of 10 | Speed passes, out of 320 | Torque passes, out of 320 | Best torque count on a single pair, out of 32 |
| ---: | ---: | ---: | ---: | ---: |
| 650 | 10 | 320 | 71 | 9 |
| 787.5 | 10 | 320 | 160 | 19 |
| 925 | 1 | 311 | 216 | 23 |
| 1,062.5 | 10 | 320 | 239 | 24 |
| 1,200 | 10 | 320 | 248 | 25 |

The torque motor changes with the selected brake. Its magnitude is half the nominal brake setting in each case. This matters when interpreting the increase in passes. Under steady torque the two panels agreed on only 103 passes in 400 cold reverse starts, compared with 250 cold forward, 274 moving reverse and 307 moving forward.

The [comparison by initial condition](../reports/five-loads-comparison.json) is a follow-up to the original score. Among the 1,600 lightweight torque cases there were 75 passes only at 5 fs and 83 only at 1.25 fs. The corresponding speed panels agreed on every pass decision. Among common passes the largest change in mean torque was 23.52 pN nm for steady torque and 2.72 pN nm at prescribed speed. No mechanically passing launch in either service exceeded the 80 eV cap.

## Which pairs also flexed and returned?

Intersect the passing speed designs with the [original isolated compliance grades](compliance.md#which-designs-passed-both-cycles). At 1,200 pN nm five lightweight pairs passed both tests separately. Spring-varied was lightest at 122,318.586 Da and reached 1,141.389 pN nm. At 925 none passed both under the original criteria. Spring-ring ran out of travel in the first elastic calculation and passed a [wider solver check](compliance.md#what-changed-at-15). None of the ten reached the separate 80% stiffness target.

Neither the isolated follower nor the rigid drive run models actual motion while the teeth flex. The [loaded contact study](loaded-mesh.md) allows the teeth to deform at individual angles. [Reconstruct any of these twelve pairs](gear-bodies.md#reconstruct-a-shape) or [recover the starts](gear-bodies.md#recover-a-launch-and-both-scores).

On the hardest reverse start, [changing the setting by just 0.1%](brake-margin.md#what-changed-when-we-eased-the-brake) changed the result for spring-ring. Holding geometry fixed and swapping follower inertia reproduced the donor’s clearance margin in all 12 cases.

## Verify the published scores

The 7,680 [stored launches](../reports/five-loads.json.gz) took 2,576,220,685 steps including 130,032,000 from the earlier study. Two separate passes recomputed the 240 specified starts on the Spark, 79,862,294 steps per pass. Both agreed exactly with the original launch records. They do not increase the number of observations.

```sh
python scripts/workshop/grade_loads.py --check
python scripts/workshop/compare_loads.py --verify
```

Neither command reruns the motion. To check against a full set of private launch groups and repeat the 240 starts on a compatible build, use `python scripts/workshop/grade_loads.py --verify --workers 2`. Use `--record` only in a checkout without those outputs. The [diagnostic tests](../tests/test_load_diagnostics.py) verify agreement between the individual trajectories, direction breakdowns and aggregate tables.
