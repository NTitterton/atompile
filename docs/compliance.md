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

## Which designs passed both cycles?

**Five of the eleven passed.** The lightest of them, spring-varied, weighs 122,318.586 Da with the driver. It saves 14,016.582 Da or 10.28% of the starting mass. The same design wins under both mass limits. The [next search](lighter-gears.md) tests how much further the mass can come down.

The table gives the signed unloaded angle relative to the drawing, then the range of the four deflections in the requested direction, all in millidegrees. The target range is 20 to 40 millidegrees. These [measurements](../reports/compliance.json) used 24,359 objective evaluations in the first pass. All 99 points repeated on the same Spark.

| H16 body | Pair mass, Da | Unloaded, m° | Deflection, m° | Result |
| --- | ---: | ---: | ---: | --- |
| Reference | 136,335.168 | +38.804 | 18.815–18.816 | Too stiff |
| Ring | 122,569.712 | −78.106 | 32.005–32.007 | Pass |
| Selected | 122,686.300 | −109.808 | ≈41.637 | Too flexible |
| Spring-ring | 122,643.563 | −482.230 | 30.630 forward only | Unresolved |
| Spring-varied | 122,318.586 | +401.954 | 32.381–32.440 | Pass |
| Fixed 240317 | 122,636.070 | −341.442 | 40.834–40.848 | Too flexible |
| Fixed 240318 | 122,451.788 | −321.627 | 40.690–40.778 | Too flexible |
| Fixed 240319 | 122,640.102 | −308.735 | 41.149–41.181 | Too flexible |
| Updated 240317 | 122,698.396 | +9.585 | 26.970–26.974 | Pass |
| Updated 240318 | 122,668.411 | +208.606 | 25.833–25.835 | Pass |
| Updated 240319 | 122,662.363 | +137.267 | 27.085–27.141 | Pass |

The [updated shapes](body-topology.md#did-updating-the-map-help) all passed and their fixed-map counterparts all bent too far. Among the ten resolved designs the largest return error was under 0.001 millidegrees and the largest remaining displacement of any site was under 0.000033 Å. No original bond crossed its outer cutoff and no new pair entered the inner cutoff. These observations hold at the sampled configurations.

Spring-ring started less than 18 millidegrees from the negative angle limit. On the two reverse loads the solver stopped there. The rim held about −578 and −580 pN nm against a request for −1,000. The two apparent shortfalls in deflection cannot be scored as physical failures.

## Check the torque from energies alone

The [state audit](../reports/compliance-audit.json) used the 1,010,187 stored positions and internal forces across all 99 points. We recalculated the angle from the rim coordinates, summed the torques about the shaft, checked continuity between loads and evaluated AIREBO in the original site order. The largest discrepancies were below 0.0000000005 eV in energy and 0.00000000000005 eV/Å in a force component. These checks reproduce what was measured, including the two points at the angle limit.

An extra check rotates the rim a little in each direction with every other site held still. The centered difference of potential energy estimates the holding torque. For steps $h$ and $h/2$, combine the two derivatives as $(4D(h/2)-D(h))/3$. The difference from the force calculation tests the derivative at the recorded point. The original pass criterion concerns the difference between the **measured holding torque and requested load**.

One energy estimate missed an extra 0.1 pN nm cross-check. On the reference gear's second release the force calculation gave −0.0022 pN nm and the energy estimate gave −0.1152. We kept this result and [repeated the comparison at five step sizes](../reports/torque-probes.json). The smallest perturbation gave the largest discrepancy. At very small angles the derivative amplifies small errors in the difference of two large energies.

| Steps, µrad | Median absolute discrepancy, pN nm | Maximum, pN nm | Over 0.1 pN nm |
| --- | ---: | ---: | ---: |
| 80 and 40 | 0.0294 | 0.0705 | 0 |
| 40 and 20 | 0.0060 | 0.0196 | 0 |
| 20 and 10 | 0.0094 | 0.0737 | 0 |
| 10 and 5, original | 0.0171 | 0.1130 | 1 |

All four pairs used the same static states. This is a numerical check within one potential. Both the audit and the five-step comparison repeated in a second process. To repeat the checks with the position and force files from the reproduction commands above, put `cycle.json` at `reports/compliance.json` or use the original report from Git.

```sh
python scripts/workshop/check_compliance.py --states runs/cycle --verify reports/compliance-audit.json
python scripts/workshop/torque_probes.py --states runs/cycle --verify reports/torque-probes.json
```

## Can the follower lose more mass?

In a [second search on the updated designs](lighter-gears.md#how-light-was-the-best-passing-pair) we found seven more passes and reduced the lightest pair to 115,154.128 Da. The two even lighter candidates deflected by more than the upper limit at every load. The same angle guard blocked three other measurements. The first cohort's results above are unchanged.

## Would more solver travel resolve the remaining case?

The reverse loads on spring-ring stopped at exactly −0.5°. In a [separate diagnostic](../scripts/workshop/angle_guard.py) allow ±1.5° relative to the drawing. Use the same original coordinates, nine loads and settings. Repeat on ring, a passing design with regular openings. Compare the absolute unloaded angles, each deflection and the largest return error. Preserve both versions of the scores. A wider search can lead to a different equilibrium.

Apply the same diagnostic to any of the [twelve lighter nominees](lighter-gears.md) that reach the original angle limit. These outcomes were still unknown when we chose this check. For each drawing, evaluate all loads twice and independently check each resulting atom state before discarding the temporary arrays. The original ranking remains fixed.

### What changed at ±1.5°?

**All four previously unresolved designs passed this diagnostic.** The original guard limited motion relative to the drawing. The design requirement limits motion relative to the **unloaded equilibrium**. Spring-ring relaxed to −0.48223°. The reverse load took the rim to −0.51290°, so it needed another 0.01290° of travel. With the wider guard every measured torque was within 0.062 pN nm of its request on that gear.

| Design | Unloaded, mdeg | Four deflections, mdeg | Worst return, mdeg | Worst site return, Å |
| --- | ---: | ---: | ---: | ---: |
| Ring control | −78.106 | 32.005–32.007 | 0.000603 | 0.00000353 |
| Spring-ring | −482.230 | 30.630–30.667 | 0.000406 | 0.00000218 |

For the ring control, all nine state files had the same SHA-256 as before. For spring-ring, the two reverse endpoints shifted by about 12.896 millidegrees. The other seven angles moved less than 0.0005 millidegrees. See the [repeated readings and state checks](../reports/angle-guard.json). Each of the [three later variants](lighter-gears.md#what-happened-to-the-three-unresolved-gears) already needed more than 0.5° to relax **before** loading.

We [fixed this diagnostic](https://github.com/NTitterton/atompile/commit/56d28cda7974b4176aed0fef4e7401dce5cde79b) after the first group and before seeing the lighter results. Neither group's lightest confirmed pass changes. Future tests should allow ample travel for the initial relaxation and set separate bounds on the load response.

```sh
python scripts/workshop/angle_guard.py --seal 2eb72ec81d4d9db54ed1f4368c2e11d45c62b25ac667d3b1bc9baab4a24d2786 --check reports/angle-guard.json
```

Substitute `--verify` to repeat the force calculations.
