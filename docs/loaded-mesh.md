# What if the teeth bend while they touch?

[Mixed Teeth](mixed-teeth.md#did-a-repeating-pattern-win) found an irregular rim with lower error on a rigid contact grid than the best single repeated tooth. The difference was only 3.09%. The test on [an isolated flexible gear](compliance.md) carried its moment through the entire outer rim. A real contact can concentrate the load on just a few hydrogen sites. We want to know if the comparison survives when each tooth can bend.

Here we allow both rotors to deform together. The driver is held at a specified input angle and an external torque acts on the follower. No speed is imposed. We solve for a nearby stationary state at **each** angle independently. This measures reactions under load. It leaves rotation through a complete cycle, heating and wear open.

## Which atoms can move?

Keep the [original shaft placement](mixed-teeth.md#do-independent-teeth-smooth-the-input-torque). Clamp only carbon atoms within 10 Å of each shaft. Fix the 997 input carbons in place. The 1,587 output carbons can turn as a rigid group about their own axis. All remaining atoms, including every hydrogen, move independently. The teeth can press together or move apart.

Use the same serial LAMMPS build and AIREBO potential as the [free rim study](sector-flex.md). Both rotors are in one simulation with open boundaries. The original S8 shaft includes 864 three-coordinate carbon atoms. The original H16 has only four-coordinate carbons. The optimizer [checks the two bond graphs separately](../src/nanollm/workshop/loaded_mesh.py). Its bond metric changes how it takes steps. It contributes no energy or force.

### How the output torque enters

Let $u$ be all free displacements and $a$ the angle of the output hub relative to its seated pose. Add each displacement to the appropriate starting position. Rotate every output atom about the output axis by $a$, including the free atoms. This representation permits arbitrary tooth motion. Let $U$ be the energy of the complete pair and $T$ the signed external load in eV per radian.

$$
V(u,a)=U(x(u,a))-Ta
$$

The derivative with respect to $a$ is minus the sum of the internal moments on the entire output gear, minus $T$. At equilibrium each mobile atom also feels zero net force. The moment applied to the output hub then balances the contact reaction. We measure the input torque required to hold the driver by the same moment sum about its shaft. A smooth, lossless 2:1 reduction at the requested ±925 pN nm would require ±462.5 pN nm.

The [solver tests](../tests/test_loaded_mesh.py) check every transformed gradient on a small artificial pair, both signs of a load with an analytic solution, and a constrained minimum that stops at the angle bound. The last case must remain unresolved.

### An independent check

The [state reader](../src/atompile/mesh_state.py) recovers angle from the actual output anchor coordinates and calculates each holder moment two ways, from all atomic forces on that gear and just the anchor forces. A separate neighbor search evaluates the switched pair forces between the gears and reconstructs their torques. Record lost drawing edges, new neighbors inside the inner cutoff, cross-component reactive contacts and normalized separation. Close neighboring atoms alone do not establish a chemical bond.

The [energy check](../src/nanollm/workshop/loaded_pair.py) independently rotates each **entire** component by ±0.0001 and ±0.00005 radians about its shaft with the other component fixed. Extrapolate the two centered differences to estimate the derivative of the internal energy. Use fresh atomistic forces and no externally applied energy in these checks.

## What is compared?

Take the two selections on the original grid. `0000000000000000` is the best repeated tooth and `3010100233132320` the best indexed choice. Both use the same lightweight interior and weigh 115,570.736 Da together with the same S8 driver. The unthinned reference described below is a different assembly.

Use all 256 original input angles over a full turn of the slower gear. At each angle and for each signed load, start each drawing from its own rigid equilibrium. Use the direct torque bisection result from every fourth position on the [finer grid](mixed-teeth.md#how-to-check-all-21-drawings). This preserves the angle list while reducing interpolation error at the start. It gives **1,024 independent minimizations** across the two drawings. Neighboring angles are closely related. We do not count them as independent samples of new gears.

Score the root mean square of input torque minus the ideal signed input torque. Calculate it on the rigid seats again before comparing it with the relaxed result. Keep each torque in pN nm without rounding. A negative change from the repeated to the independently indexed teeth favors the indexed design for this objective. It does not measure a reduction in input work.

Treat every failed seat, numerical stop or invalid measurement as unavailable. Check contacts, separation, final phase and support separately. If either design lacks a usable result on any request, leave the complete comparison open. Report both directions and the subset where both designs have usable measurements. Retain the failure counts alongside every comparison.

## Does the calibration agree?

Use [mask 963 on the unthinned H16](../reports/mesh-control.json), 0.125 of a driver pitch from the start with a positive output load. The original pair has 15,792 atoms.

| Observable | Rigid seat | Relaxed pair |
| --- | ---: | ---: |
| Required input torque, pN nm | 521.933 | 341.295 |
| Input error relative to 462.5 pN nm | +59.433 | −121.205 |
| Follower holding torque, pN nm | 925.000 | 925.000 |
| Follower lag, teeth | 0.17204 | 0.19049 |
| Support force, nN | 0.21782 | 0.26545 |
| Minimum distance divided by contact diameter | 0.86040 | 0.83349 |

The required torque dropped, yet the absolute deviation from the ideal increased. This is one angle, one load and a separate reference machine. There is no measurement of efficiency here.

The hub and whole-component moment sums differed by less than 0.00004 pN nm. The independent energy differences gave 341.29561 at the input and 924.99836 at the output, within 0.00189 pN nm of the force calculation. Two separate Spark processes produced identical reports, coordinates and forces. The calculation used 506 coarse optimization calls, 151 refinement calls and two endpoint checks. The norm of free forces reached 0.000000995 eV/Å.

The largest displacements after removing the rotation of each shaft were 1.37 Å on the driver and 2.88 Å on the follower. Relaxation also relieves strain already present in the drawing. We cannot attribute all of this change to the external torque. No original edge was lost and no inter-gear pair reached the reactive cutoff. **Six additional carbon pairs** inside the follower were closer than 2 Å at the end. None were closer than 1.7 Å. To see whether this distinction affects the comparison, separately remove matched poses with any extra carbon pair inside the outer cutoff on either machine.

## Repeat the experiment

The [registered conditions](../configs/loaded-mesh.json) specify the balance, force, geometric and angular tolerances. The ordinary fixture checks for each case use both starting and final coordinates. Retain any solver stop or endpoint discrepancy, and count how many results are usable. Re-evaluation of the potential at the endpoint and the separate moment derivative check use fresh force engines. These endpoint tests cannot exclude transient contacts on the numerical path or prove that a local equilibrium is the unique minimum.

Use the [serial LAMMPS build](bevel-flex.md#reproduce-the-comparison) and [rigid scan](mixed-teeth.md#how-to-check-all-21-drawings). For a new calibration use `mesh_control.py --record` with new paths for `--out` and `--states`, then `--verify` on those paths. The calibration report fixes both the force library and the solver.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/mesh_plan.py --verify --scan "$(shasum -a 256 reports/tooth-scan.json | cut -d' ' -f1)"
plan="$(shasum -a 256 reports/mesh-plan.json | cut -d' ' -f1)"
for stage in record repeat audit recheck
do
    python scripts/workshop/mesh_contact.py "$stage" --plan "$plan" --workers 2
done
```

For a new plan use `--record` before `--verify`. To divide the [work](../src/nanollm/workshop/mesh_trials.py) across processes, use nonoverlapping intervals of input angle indices from `--start` inclusive to `--end` exclusive at every stage. Each angle includes both signs and both drawings. Run `pack` and `verify` on the full inventory. After publication, `check` will read the scalar measurements without rerunning LAMMPS.

All designs on this page derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Preserve the [original license](../third_party/Diamond_Machine_Parts.LICENSE).

### Read a score

The [grader](../src/atompile/mesh_results.py) retains five kinds of result. `no seat` means the direct rigid check supplied no admissible starting point. `unresolved` marks numerical stops or failures of a consistency check. `excluded` marks a geometric violation. `failed` is a resolved pose outside the allowed phase or support limit. Only `usable` poses can enter an RMS comparison. We report every applicable reason even if more than one limit is exceeded.

* `full` is empty unless the entire group passed on both drawings. It reports the relaxed result.
* `matched` keeps exactly the same angle and load combinations on both gears for both the rigid and relaxed calculations. A difference based on incomplete coverage describes that subset alone.
* `no_extra_carbon` applies the extra geometric screen motivated by the calibration. Both drawings drop out of a match if either gained a close carbon neighbor at either endpoint.
* `pitch` groups the results by which of the sixteen pitch intervals is being traversed. `driver_phase` groups them by the fractional progress through a pitch. Each grouping counts the same observations.

Check the [receipts](../scripts/workshop/check_mesh.py) before [grading](../scripts/workshop/grade_mesh.py). For each new output run `--record` first. Both programs take `--plan` and `--measurements`, the SHA-256 values of `reports/mesh-plan.json` and `reports/mesh-contact.json`. Grading also requires `--audit`, the SHA-256 of `reports/mesh-audit.json`.

## Read an atomic state

Get the [public loaded-mesh tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/loaded-mesh) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py loaded-mesh
```

The [portable reader](../src/atompile/loaded_gears.py) only needs the Parquet tables and the corresponding manifest. It uses no optimizer or trained weights. A calibration fixture on the Spark reconstructed all 15,792 sites and their forces and reproduced the 341.29519 pN nm input reaction. The full practice snapshot will follow the measurements.

Each `measurements` row represents one request. Use its `offset` in the `states` table **of the same split**. A null offset means there is no final pose. A stored pose still needs its status checked. A measurement can have a complete set of coordinates and fall outside the geometric or numerical limits.

```python
from atompile import loaded_gears as gears

# Verify the default local copy against the published table guide.
db = gears.evidence("artifacts/experiments/loaded-mesh")
row, detail = next(gears.sequence(db, "calibration"))
state = gears.endpoint(db, row)
print(row["initial_input_pN_nm"], state.analysis["driver"]["total_pN_nm"])
print(detail["check"]["error_pN_nm"])
print(state.analysis["contact"]["pair"])
atoms = state.ase()  # optional ASE extra
print(atoms.get_potential_energy(), atoms.get_forces().shape)
```

`state.values` has one row per atom with three final coordinates in Å and three internal force components in eV/Å. The driver’s 4,518 sites come first. The pair has 13,880 sites for either practice drawing. `state.assembly.initial` contains the original coordinates at the rigid seat. To measure deformation in the follower, remove the rotation of its hub around its own axis at (81.5, 0, −5.75) Å. The initial and final states also differ in how much strain remains from the drawing. The separate `site` indices in the ASE arrays and the two nearest contact indices are local to each rotor, starting at zero.

`gears.grade(db)` only needs the task and practice measurements. It rebuilds the matched, signed comparisons without fetching any of the atom arrays. To check the moments and geometry themselves, load the rotors and the corresponding states as well. The [package audit](../scripts/workshop/pack_mesh.py) checks every endpoint against the original calculations.

## Which starting poses were frozen?

The [rigid check](mixed-teeth.md#what-happened-between-the-sampled-angles) found that adding intermediate angles reversed the original ordering. Both original drawings remain in this test. All 1,024 [starting poses](../reports/mesh-plan.json) come from their own rotor, angle and signed load on the bisection grid. Two reconstructions agreed. Every fourth angle on that grid gives one of the original input angles. At those angles the indexed design still had 3.09% lower rigid RMS error. This flexible test measures the effect of relaxation there. Inferring performance between those angles would require more measurements.

## Did independent tooth cuts still help?

**More poses were usable with the indexed teeth, but input torque was less even on the common poses.** Neither gear provided a complete test. The indexed gear supplied 315 usable results out of 512, compared with 281 for the repeating gear. Both were usable at 275 of the same combinations of angle and load. Only the indexed gear worked at 40 more, only the repeating gear at six, and neither at 191.

| Drawing | Usable | Failed the phase limit after solving | Numerically unresolved | Total |
| --- | ---: | ---: | ---: | ---: |
| Repeated | 281 | 96 | 135 | 512 |
| Indexed | 315 | 93 | 104 | 512 |

The table below compares root mean square error from the ideal input torque in pN nm. Smaller is better. Compute the rigid and relaxed errors on **exactly the same pairs** in each row.

| Load (pN nm) | Matched cases | Rigid repeated | Rigid indexed | Relaxed repeated | Relaxed indexed | Change after relaxation, indexed vs repeated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| −925 | 148 / 256 | 177.52 | 180.59 | 123.25 | 153.59 | +24.61% |
| +925 | 127 / 256 | 165.45 | 163.11 | 117.33 | 133.04 | +13.39% |
| Both | 275 / 512 | 172.05 | 172.74 | 120.55 | 144.46 | **+19.83%** |

On the common cases the rigid lead had already disappeared. Restricting the original rigid seats to this subset takes the indexed gear from 3.09% better to 0.40% worse, before applying any deformation. Allowing relaxation increased its disadvantage by another 23.22 pN nm. The indexed gear came closer to the ideal at 119 of the 275 relaxed poses and farther away at 156. We cannot assign a full-grid winner from this subset. These held positions say nothing about how much power a moving gear delivers.

Every usable result on either drawing had at least one additional carbon pair inside the outer cutoff in a checked state. The stricter comparison excluding those pairs has **no observations**. A neighbor in this interval alone does not tell us whether a new bond formed.

### How much of the calculation can be replayed?

The [measurement report](../reports/mesh-contact.json) and [case records](../reports/mesh-contact.json.gz) cover both traversals of all 1,024 requests on one Spark. Seven stopped without a final state. The [endpoint audit](../reports/mesh-audit.json) covered the other 1,017, including unresolved results, with 14,115,960 atomic positions and forces. Fresh force and energy calculations reproduced those stored values. The largest discrepancy between a force moment and its independent energy derivative was 0.00283 pN nm. Agreement on an endpoint does not mean the solver reached equilibrium there.

The [scores](../reports/loaded-mesh.json) keep each unusable case, including overlapping flags, and provide the common-pose comparison by direction, pitch and position within a pitch. The raw records preserve the original rigid seats even where relaxation failed.

The [finalist study](flexible-finals.md) reuses a balanced subset of 128 requests. [Held Shapes](held-shapes.md#follow-an-older-pose) shows how to match each measurement back to its original state in this archive.

The [four additional finalists](flexible-finals.md#could-the-flexible-model-hold-the-same-poses) shared 29 usable signed positions with the original two wheels on the smaller panel. The learned two-cut drawing lost two of Uniform’s 32 usable positions.
