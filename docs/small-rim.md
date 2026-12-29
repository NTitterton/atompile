# How small can a compliant H16 gear be?

Shrinking the interior saves mass. Shrinking the outside can change whether the teeth engage. **Nine of the 187 H16 tooth shapes have the same smallest swept diameter, 10.4155 nm.** That is about 4.02% below the 10.8515 nm [Shims](shims.md) follower. Which of those nine can use a lightweight center and still recover after loading? What happens when we put the smaller gears back in the drive?

## Cross nine rims with four interiors

We recomputed the diameter of [every tooth shape](shape-budget.md#what-changed-besides-mass) from the farthest atom center, including hydrogen. All nine ties hold before rounding. Use the same uncut S8 driver throughout. Keep four reference gears with the original Shims teeth, mask 963. The other 36 combinations use masks 204, 460, 461, 716, 718, 972, 973, 974 and 975.

| Interior | Known result with mask 963 | Mass removed by the interior | Range of pair masses at minimum diameter |
| --- | --- | ---: | ---: |
| Reference | Too stiff | 0 | 135,085.344–137,904.832 Da |
| [Six regular openings](body-cuts.md) | Pass | 13,765.456 Da | 121,319.888–124,139.376 Da |
| [Site search 296](lighter-gears.md) | Pass | 21,181.040 Da | 113,904.304–116,723.792 Da |
| [Site search 434](lighter-gears.md) | Too flexible | 22,820.754 Da | 112,264.590–115,084.078 Da |

The last two bodies both come from seed 240317 with a refreshed map. We chose these examples after measuring them with mask 963. There are 21 new pairs at or below 90% of the reference mass, and 30 at or below 100%. The 100% limit counts both rotors and all caps, 136,335.168 Da.

Each tooth cut renumbers the surviving sites. We mapped each deleted carbon back to [Tom Moore’s intact drawing](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) before applying the cut in the new gear. The [geometry check](../src/nanollm/workshop/small_rim.py) verifies the same 3,100 editable sites and bonds inside 4 nm. The hydrogen caps on the new interior are confined to the central region. Each interior saves exactly the same total mass on all ten rims.

This diameter is a lower bound **within the catalog of tooth cuts and protected rims**. Body edits cannot remove any site beyond 3.2 nm. In particular, they cannot remove the outermost site. Finding one passing gear at this bound would settle the diameter question for this family. If none passes, other interiors might still work. The dimensions describe atom centers, excluding atomic radii, housing clearance, shafts and motor.

## Two separate requirements

**Deflect and return.** Repeat the [nine-point static cycle](compliance.md#the-design-brief) on each new follower. Hold the hub fixed out to 1 nm and rotate the rim from 4 nm outward as a unit. Test ±1,000 pN nm twice, unloading after each step. Require 20–40 millidegrees in the applied direction and return to within 0.2 millidegree and 0.001 Å at every site. Repeat each calculation on the same host. Check the full forces, recovery and energy derivatives at the saved coordinates. A numerical failure remains unresolved. Among passing minimum-diameter gears, rank by pair mass under each budget.

**Transmit motion.** Run all 40 drawings in the rigid [Five Loads](five-loads.md#which-starts-must-pass) simulator at a nominal brake setting of 925 pN nm. Keep the original shaft separation of 8.15 nm. The smaller gears also get a second mounting that brings the shafts closer by the exact radius reduction. This restores the original overlap of the two swept circles. Keep the axial offset and register unchanged.

| Mounting | Axis separation | Swept box for the pair |
| --- | ---: | --- |
| Reference | 8.1500 nm | 16.9704 × 10.8515 × 4.8444 nm |
| Smaller, same axes | 8.1500 nm | 16.7524 × 10.4155 × 4.8444 nm |
| Smaller, closer axes | 7.9320 nm | 16.5344 × 10.4155 × 4.8444 nm |

The [lineup](../reports/small-rim-plan.json) fixes 76 mountings. Test eight starting teeth, in motion and from rest, forward and reverse, at both 5 and 1.25 fs, using each of the two drives. That gives 9,728 launches, including 256 from the [first body comparison](body-cuts.md#what-changed-under-load). Check those 256 against new runs. Run the other 9,472 twice. Require **all** starts at both step sizes and respect the 80 eV input limit. Count failures and step disagreements even if no machine meets the requirement.

Report the lightest qualifying entry for each mounting and service. The static and rigid studies can both pass on the same drawing without establishing that the teeth can mesh while bending. Durability remains open. The [rules](../configs/small-rim.json) keep both outcomes separate.

## Verify the lineup

From a checkout with the [base environment](../AGENTS.md#checks), run the following before measuring the machines.

```sh
python scripts/workshop/small_rim.py --verify
```

The plan lists the removed carbon indices in three coordinate systems, the atom and bond digests, moments, masses, spans and swept dimensions. Keep the [CAD license](../third_party/Diamond_Machine_Parts.LICENSE) with any derived structures.

## Repeat the elastic test

For each of the 36 new drawings, [solve the two cycles](../scripts/workshop/small_rim_cycles.py) starting from the actual capped part. Carry each equilibrium into the next calculation at the new torque. Keep an interrupted sequence and mark it unresolved. Save the positions and internal forces in the order of the finished part. Reuse the published cycles on the four reference rims.

[Check every saved state](../scripts/workshop/check_small_rim.py) by reconstructing the angle, reaction and displacements from the atomic arrays, then calculate forces and energy again in the original atom order. Rotate the rim slightly to each side and estimate the torque from energy differences at two step sizes. Verify the swept diameter from the displaced atoms as well. This separate calculation still uses the same force field.

With the [pinned LAMMPS build](bevel-flex.md#reproduce-the-comparison) and a fresh output directory, run both passes. Set `LIBRARY` to its shared library path and `STATES` to a writable directory. If the results are already present, verify them in place with the matching atom arrays.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PLAN=dff55d11eb916eb7e419fe14ceeec2d44ea99e083eaf40dfd6994d3cd05f1eb3
for step in record verify
do
  python scripts/workshop/small_rim_cycles.py --plan "$PLAN" --root "$STATES" \
    --library "$LIBRARY" --workers 2 --"$step"
done
CYCLES=$(sha256sum reports/small-rim-elastic.json | cut -d' ' -f1)
for step in record verify
do
  python scripts/workshop/check_small_rim.py --plan "$PLAN" --cycles "$CYCLES" \
    --library "$LIBRARY" --root "$STATES" --"$step"
done
```

## Verify the motion comparisons

Build the [native kernels](../AGENTS.md#which-native-code-do-i-need). Set `STARTS` to a new working directory. Each group of eight launches has an identity containing the drawing plan, source and kernel digests, mounting, initial tooth, solver step and pass through the grid. A restarted run checks its completed files and runs the remaining groups.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PLAN=dff55d11eb916eb7e419fe14ceeec2d44ea99e083eaf40dfd6994d3cd05f1eb3
for phase in measure repeat pack verify check
do
  python scripts/workshop/small_rim_drive.py "$phase" --plan "$PLAN" \
    --root "$STARTS" --workers 4
done
```

The [first pass](../src/nanollm/workshop/small_rim_drive.py) takes the existing rows for the full-size reference and regular openings. The second runs every launch, including those two controls. Check the two complete passes for exact equality on the same machine. The `check` command alone verifies the final archive using the scalar readings, with no new launch. It checks the operating conditions, time grid, acceptance rules, energy and brake calculation.

The [scorer](../src/atompile/small_rim.py) matches on drive, starting tooth, direction and startup mode. It reports the worse of the two step sizes on a common success. The lower bounds for torque, brake work and power can come from different starts. Mean work with zeros assigns zero to any start that fails either step size. Moving the shafts closer can add passes and lose others, so keep both counts.

Use the hashes of the two-cycle record, independent audit and motion receipt for the [final comparison](../scripts/workshop/small_rim_report.py). The filenames and exact settings are pinned.

```sh
python scripts/workshop/small_rim_report.py --plan "$PLAN" \
  --cycles "$CYCLES" --audit "$AUDIT" --drives "$DRIVES" --verify
```
