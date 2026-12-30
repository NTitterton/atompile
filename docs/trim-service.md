# How much extra load can a trimmed gear take?

At 1,000 pN nm the [lightest successful trim](edge-trimming.md) weighed 122,612.813 Da. It still needed 284.657 Da more than the regular pattern in the same 90% budget. Can it pass at 1,070? Can any cut near it beat the regular gear under that gear's actual mass?

## What was fixed before the measurements

[The protocol](../configs/trim-service.json) follows two existing paths from the [same nine-opening drawing](load-paths.md). Each step removes one exposed carbon chain. One policy protects the weakest of four spring responses, the other their mean. The earlier 1,000 pN nm scores are known. We chose the window after seeing them. Only the new loads and launches are prospective.

| Question | Rule |
| --- | --- |
| Does the earlier winner survive? | Test the weakest-direction policy at step 31. One failed or unresolved sign means no. |
| What else works near it? | Include steps 30 through 39 of **both** paths. Report both within-path minima, a pooled minimum and every tie. |
| Is any winner light enough? | Report three inclusive limits separately. At most 90% of the solid pair means 122,701.651 Da on the integer millidalton grid. Mass matching the regular drawing means 122,328.156 Da. The last target is 122,000.000 Da. |
| How did the two original 90% entries change? | Compare step 31 on the weakest path and step 30 on the mean path to their own earlier signed results. |
| Does the machine turn? | Drive both of these entries regardless of the static result. Add any other lightest all-sign pass and all ties. |

The two paths share steps 32–35 and 37–39. That gives **13 distinct interiors** from 20 steps. Each shared drawing counts once in the combined results. The mass includes both rotors. The reference pair has the solid H16 interior with tooth profile 963 and the same S8 driver.

## Two different tests

First rebuild the carbon deletions, hydrogen caps and bond graph. Verify the mass, inertia, unchanged envelope, and all 4,768 outer atoms beyond 32 Å. Check that all drawings support the original mounts and applied force fields. Solve the spring problem again to catch any disagreement with the recorded cuts. The two-control spring estimate uses the 1,000 pN nm calibration before scaling to the new load. It cannot qualify a gear.

Use the [service loads](service-loads.md) fixture at 1,070 pN nm. Each opposed sector pair gets both signs starting at the same unloaded minimum. Release after each push. Retain failures. Repeat the sweep with jobs submitted in reverse order and reverse the order of diameters and signs within each drawing.

Run the [service motion](service-motion.md) test separately. Use the original coordinates, 16 start positions, both directions, rolling and cold starts, speed and torque drives, and both 5 fs and 1.25 fs integration. Repeat the groups in reverse order. A moving design qualifies for a drive only if it passes the static test and all the requested starts on both steps. Pair each candidate with the original free 92% and regular 90% draws. Report gains and losses even where nobody qualifies. Keep the power and torque measured in rigid motion separate from the nominal loading in the flexible test.

The shapes share ancestry and all runs use one Spark. A repeat tests reproducibility on this machine. This exercise does not measure endurance or thermal reliability.

## Recover the geometry

Use the [workshop setup](../AGENTS.md#checks) and the original reference drawings. Keep measurement workspaces separate from published reports. Use `record` only for a fresh plan and `verify` to reproduce one.

```sh
python scripts/workshop/trim_service.py validate
python scripts/workshop/trim_service.py verify
```

## The boundary predicted by the springs

The [frozen plan](../reports/trim-service-plan.json) contains all deletion lists. For each sign take `1.07 × deflection_mdeg` from its calibration. The largest predicted response of step 33 is **39.994 millidegrees**, just inside the ceiling of 40. Step 34 is the first to beat the regular drawing's actual mass, by 33.677 Da, but its forecast is **40.502 millidegrees**. The 39th cut ends at 121,972.113 Da. The model of springs alone does not tell us whether a displaced atom will come back.

## Replay the flexible tests

Use the [pinned LAMMPS build and force field](bevel-flex.md#reproduce-the-comparison). Keep the first and second state directories. A fresh directory is required to recreate the states. After publication use `check` to regrade from the compact reports alone. It does not recover the original coordinate arrays.

```sh
python scripts/workshop/trim_loads.py measure --workers 4
python scripts/workshop/trim_loads.py repeat --workers 4
python scripts/workshop/trim_loads.py verify
python scripts/workshop/trim_loads.py check
```

## Measure the selected gears in motion

Each drawing gets 256 launches. A group contains both drives and four starting conditions at one clock and one step. The driver checks the static archive before accepting the list. The two nominated probes stay in even if neither passes. Each additional tie gets the same test budget. A second pass reorders all groups.

Set `LOADS` to the SHA-256 digest of the published static summary. Use `record` once for new measurements and `verify` to compare against existing reports.

```sh
python scripts/workshop/trim_drive.py validate --static "$LOADS"
python scripts/workshop/trim_drive.py measure --workers 4 --static "$LOADS"
python scripts/workshop/trim_drive.py repeat --workers 4 --static "$LOADS"
python scripts/workshop/trim_drive.py verify --static "$LOADS"
python scripts/workshop/trim_drive.py check
```

## Compare identical starts

Replay the twelve original service drawings and the selected trims. Each qualified set has its own minimum mass and maximum guaranteed output torque. The torque figure is the lowest mean over the required starts on both integration steps. Include every tie. An empty feasible set has no winner. Compare with `free-92` and `ring-90` directly to see individual gains and losses. The pooled ranking covers only the trims selected for motion. An omitted, slightly heavier trim could perform better.

Use `python scripts/workshop/grade_trim.py check` after publication. To create a new record give `record` the digests of `reports/service-motion.json`, `reports/trim-drive.json` and `reports/trim-loads.json` as `--parents`, `--launches` and `--static` respectively. Repeat with `verify`.
