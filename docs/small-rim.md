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

You can replay an already measured range in a separate process while other groups are still running. For example, after the first 152 groups finish, run `python scripts/workshop/repeat_rim_groups.py --plan "$PLAN" --root "$STARTS" --workers 2 --start 0 --end 152`. Indices start at zero and exclude the end. Give each process a disjoint range. Finish these jobs before the ordinary `repeat` phase. It checks the completed files, fills every gap and verifies the whole inventory. The [range check](../scripts/workshop/repeat_rim_groups.py) uses the same launch and comparison functions as that phase.

To divide the first pass too, use the same range command with `--phase measure`. Never put two workers on the same group and phase at once. Already completed files are checked when the full pass reaches them. If the jobs are on different machines, use separate directories and report them as different runs.

The [first pass](../src/nanollm/workshop/small_rim_drive.py) takes the existing rows for the full-size reference and regular openings. The second runs every launch, including those two controls. Check the two complete passes for exact equality on the same machine. The `check` command alone verifies the final archive using the scalar readings, with no new launch. It checks the operating conditions, time grid, acceptance rules, energy and brake calculation.

The [scorer](../src/atompile/small_rim.py) matches on drive, starting tooth, direction and startup mode. It reports the worse of the two step sizes on a common success. The lower bounds for torque, brake work and power can come from different starts. Mean work with zeros assigns zero to any start that fails either step size. Moving the shafts closer can add passes and lose others, so keep both counts.

Use the hashes of the two-cycle record, independent audit and motion receipt for the [final comparison](../scripts/workshop/small_rim_report.py). The filenames and exact settings are pinned.

```sh
python scripts/workshop/small_rim_report.py --plan "$PLAN" \
  --cycles "$CYCLES" --audit "$AUDIT" --drives "$DRIVES" --verify
```

## How small could a compliant follower be?

**The minimum diameter in this catalog, 10.4155 nm, is feasible in the isolated elastic test.** Of 36 minimum-diameter pairs, 18 passed. Twelve also fit the 90% mass budget. Under either mass budget the lightest passing pair tested was `975.240317-refresh-296` at **113,904.304 Da**. Including caps, its 4,518-atom driver and 9,106-atom follower weigh 16.45% less than the reference pair. The follower diameter is 4.02% smaller. Other interiors could still reduce the mass further.

The lightest passing follower moved 37.537 to 37.549 millidegrees on its four loaded steps. On return, the worst angular error was 0.00077 millidegrees. The greatest remaining displacement at any site was 0.0000210 Å. [Here are the original traces](../reports/small-rim-elastic.json.gz) and [per-gear verdicts](../reports/small-rim-elastic.json). The ranges below cover all four signed loading steps on all nine tooth profiles per interior.

| Interior | Deflection, millidegrees | Passed | Limiting requirement |
| --- | ---: | ---: | --- |
| Reference | 18.815–18.816 | 0 / 9 | Too stiff |
| Regular openings | 32.005–32.008 | 9 / 9 | Within range |
| Search step 296, 1,744 interior carbons removed | 37.535–37.552 | 9 / 9 | Within range |
| Search step 434, 1,878 interior carbons removed | 41.649–41.690 | 0 / 9 | Too flexible |

All 36 returned within both tolerances. Changing the teeth had a very small effect on deflection compared with changing the interior. The fixture constrains the entire outer rim to move as one piece. This limits what we can learn about local tooth compliance. A narrow rim can also lose contact with the other gear. We test motion separately.

The Spark repeated all 324 states. The [independent check](../reports/small-rim-audit.json) examined 3,214,188 atom records and found a maximum torque discrepancy of 0.149 pN nm rounded up. No original bonds failed the distance check. Each state had two to five additional close carbon pairs, so fixed bond connectivity remains an assumption when interpreting the shape. [Recompute the qualifications](../tests/test_small_rim_results.py) from the public files.

## Did the smaller gears work in motion?

**No minimum-diameter drawing satisfied both the elastic requirement and the full launch test**, even for the speed controller alone. At the original shaft separation every one of the 36 smaller assemblies missed every paired start. Moving the shafts 0.218 nm closer recovered 683 of the 2,304 paired starts. Just seven used steady torque.

Count a start once and require success at **both** time steps. Each drawing gets 32 starts per drive. All rows use the same nominal brake setting of 925 pN nm. The first two rows include drawings above the original mass budget. The final row compares the original teeth on the same interior.

| Drawings and mounting | Passing with speed control | Passing with steady torque |
| --- | ---: | ---: |
| All 36 smaller, original axes | 0 / 1,152 | 0 / 1,152 |
| All 36 smaller, closer axes | 676 / 1,152 | 7 / 1,152 |
| 18 compliant smaller, closer axes | 360 / 576 | 3 / 576 |
| Lightest compliant smaller, mask 975, closer axes | 7 / 32 | 1 / 32 |
| Same interior, reference teeth 963, original axes | 31 / 32 | 24 / 32 |

Only `972.240317-refresh-434` passed all 32 speed-controlled starts on the closer mounting. The minimum mean torque over those starts and time steps was 888.232 pN nm. Its interior bent **too far** in the elastic test. It missed every steady-torque start. The best compliant drawings under speed control, `716.240317-refresh-296` and `972.240317-refresh-296`, each passed 30 of 32 and again missed every steady-torque start.

The closer mounting avoided every collision stop in this sweep. All 2,304 steady-torque integrations at the closer setting completed. Only seven **pairs** met the acceptance criteria. A completed run alone tells us little about the ability to drive the brake.

Both the 90% and 100% mass budgets have empty joint leaderboards. The [final scores](../reports/small-rim.json) include all mounting and interior comparisons. The [launch archive](../reports/small-rim-drives.json.gz) and [receipt](../reports/small-rim-drives.json) cover 9,728 integrations and 3,180,486,783 steps per complete pass. The Spark repeated all 9,728 exactly, including the 256 earlier control trajectories. This rules out those particular drawings at these two settings. Other tooth cuts, installations and interiors remain open.
