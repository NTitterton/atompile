# What is the lightest gear that flexes and returns?

A compliant part has to move by **enough** under load, avoid moving too far, then come back. An especially stiff part can fail the first requirement. This exercise specifies a small angular range for the outer rim of H16 and ranks the passing designs by the mass of the complete S8–H16 pair.

The test covers all eleven machines that fit the [Five Loads envelope](five-loads.md#which-parts-count). Each has the same S8 driver, the same teeth on H16, and a different body between the hub and rim. Keep the original mass budgets of 136,335.168 and 122,701.6512 Da. Test the H16 follower **in isolation**. S8 contributes mass but exerts no force in this fixture.

## The design brief

Hold the shaft region fixed. Allow the outer rim to rotate freely about its axis. Apply a torque to the rim, release it, and reverse. Repeat the cycle once more. The nine requested torques, in pN nm, are

$$
0,\quad +1000,\quad 0,\quad -1000,\quad 0,\quad +1000,\quad 0,\quad -1000,\quad 0.
$$

- **At each of the four loads** the rim must turn **0.020° to 0.040°** in the requested direction, relative to its initial unloaded equilibrium.
- **At each of the four releases** the rim must return within **0.0002°** of the same initial equilibrium. Every atom must return within **0.001 Å** of its position there.
- Every step, including the initial equilibrium, must meet the numerical checks below. Retain unresolved results separately. Record failures of the bond distance and close contact checks. Rank by the lowest total moving mass among passing pairs in each budget, breaking ties by order in the [lineup](../reports/five-loads-plan.json). Show an empty result if none passes.

The tolerances define a practice problem. We chose the deflection range using earlier [measured stiffnesses](body-cuts.md#what-did-the-lighter-body-cost-in-stiffness). A linear estimate at 1,000 pN nm gives roughly 0.019°, 0.032° and 0.042° for the original body, regular openings and varied openings. These estimates give examples on both sides of the range. They tell us little about return after unloading. All eleven drawings and the rules are public before running the complete comparison. The exercise is unsuitable as a hidden model test.

## Why start at zero torque?

The relaxed drawing held at zero angle already requires a torque. The original H16 body needs about −2,062 pN nm to hold it there. The first two light designs need about +2,440 and +2,637 pN nm. Those values come from the [fixed-angle measurements](../reports/body-settled.json). Treating the drawing as the relaxed unloaded state would hide a change larger than the applied load.

Keep every original site within 10 Å of the axis fixed. The sites at or beyond 40 Å share one rotation $\theta$ in radians. Every interior atom moves independently in three dimensions. At each load $T$, expressed in eV per radian, minimize

$$
U(\mathbf x,\theta)-T\theta
$$

using the same serial LAMMPS AIREBO model and nonperiodic boundaries as in the fixed-angle test. Use the drawing for the first load. At every subsequent load, start from the **previous** coordinates and angle. An angular limit of ±0.5° protects the numerical search. Reaching that limit marks the result unresolved.

The [solver](../src/nanollm/workshop/compliance.py) uses a spring displacement field to help the interior move with the rim during optimization. A separate set of variables can undo or change every interior displacement. Differentiate both terms when pulling the forces back into those coordinates. Only the external torque and AIREBO potential contribute to the objective. We tested the derivative by finite differences and the loading path on a spring with a known unloaded angle. A numerical pilot on the reference tested residual tolerances over the first three points.

### What makes a measurement usable?

After optimization recompute the forces and energy with a fresh LAMMPS instance. At the recorded point require all of the following.

| Check | Limit |
| --- | ---: |
| Norm of the full free force vector | 0.000025 eV/Å |
| Absolute difference between applied torque and holding torque on the rim | 0.1 pN nm |
| Residual torque over all sites | 0.00001 eV/rad |
| Norm of resultant force on the whole follower | 0.000001 eV/Å |
| Largest change in any force component on recomputation | 0.000002 eV/Å |
| Absolute change in potential energy on recomputation | 0.000002 eV |

For the structural checks, fail a point if an original bond leaves the outer cutoff or an extra pair is within the inner cutoff. Preserve the counts of additional close pairs by element. See [the distance tests](../scripts/workshop/body_twist.py). A distance check cannot establish a bond order.

This is a sequence of static local equilibria without a heat bath. It tests recovery at the specified points. It does not measure survival through intermediate angles, fatigue, a time to recover or operation of meshing gears under deformation. [Rigid drive tests](five-loads.md) answer a separate question.

## Reproduce the exercise

Use the [pinned serial build](bevel-flex.md#reproduce-the-comparison) with `NANOLLM_LMP` and `NANOLLM_CH` set. Pass `--library` to set the shared library path if needed. The [rules](../configs/compliance.json), [runner](../scripts/workshop/compliance.py) and [scorer](../src/atompile/compliance.py) keep the prescribed load order. Repeating a full run uses the same numerical build in a new process.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/compliance.py --record cycle.json --states runs/cycle
python scripts/workshop/compliance.py --verify cycle.json --states runs/cycle
python scripts/workshop/compliance.py --check cycle.json
```

The last command checks the score from stored readings without running LAMMPS. Omit `--states` on both of the first two commands to skip saving the full atom arrays. Each binary file holds six little-endian float64 values per finished follower site in its original local order. Read positions in Å and then forces in eV/Å. Forces include the interactions of the gear atoms only. Each point has a SHA-256 of those bytes. Include [Tom Moore’s license](../third_party/Diamond_Machine_Parts.LICENSE) with exported structures.
