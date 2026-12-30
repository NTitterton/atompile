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

## Which cuts passed at 1,070 pN nm?

Only **step 33**, shared by the two policies. The pair weighs **122,416.605 Da**. That saves 196.208 Da over the previous winner at 1,000 pN nm, and 2,660.904 Da (2.13%) over Free 92 at this load. It still costs 88.449 Da more than Ring 90. Ring 90 failed every sign.

The [104 measurements](../reports/trim-loads.json) resolved twice. Of these, 90 returned to the unloaded state and 76 met both the twist and release limits. Each row has eight trials. The last column identifies failures by opposite sectors and sign. A dagger marks a failed return.

| Path and step | Pair mass, Da | Peak twist, millidegrees | Passed | Returned | Misses |
| --- | ---: | ---: | ---: | ---: | --- |
| weakest-30 | 122,710.917 | 53.685 | 7 | 7 | 37+† |
| mean-30 | 122,698.906 | 52.816 | 4 | 4 | 04+†, 15+†, 26+†, 37+† |
| weakest-31 | 122,612.813 | 54.136 | 7 | 7 | 37+† |
| mean-31 | 122,600.802 | 53.257 | 4 | 4 | 04+†, 15+†, 26+†, 37+† |
| both-32 | 122,514.709 | 53.932 | 7 | 7 | 37+† |
| both-33 | 122,416.605 | 39.656 | 8 | 8 | — |
| both-34 | 122,294.479 | 55.569 | 5 | 7 | 26+, 26-, 37+† |
| both-35 | 122,256.430 | 55.562 | 5 | 7 | 26+, 26-, 37+† |
| mean-36 | 122,182.348 | 55.904 | 5 | 7 | 26+, 26-, 37+† |
| weakest-36 | 122,170.337 | 40.310 | 6 | 8 | 26+, 26- |
| both-37 | 122,096.255 | 40.735 | 6 | 8 | 26+, 26- |
| both-38 | 122,022.173 | 41.026 | 6 | 8 | 26+, 26- |
| both-39 | 121,972.113 | 41.147 | 6 | 8 | 26+, 26- |

The earlier winner, weakest-31, lost a return on 37+. The other original probe, mean-30, still passed just four signs. The spring forecast called six drawings compliant. Five missed, including both original probes. The simulated response of step 33 left 0.344 millidegrees to the ceiling.

None of the seven entries within the mass of Ring 90 passed. All seven twisted too far on both signs of 26. [An exchange test](trim-exchange.md) asks whether moving a chain without changing mass helps at steps 34 and 39.

Use `LOADS=e38090cc2be5c85d38654dd159711a61c9dc5c3d1d1aa473af2ca2715661a4c1` above. The motion trials cover the two original probes and step 33.

## Can step 33 start under load?

It passed **64 of 64** starts under prescribed speed. Under steady torque it passed all 32 starts already in motion, but just 16 of 32 from rest. At each of the 16 starting positions, **exactly one direction worked from rest**. Positions 2, 5, 10, 11 and 13 worked in reverse. The other eleven worked forward. A fixed position and a choice of which way to turn are different design requirements.

| Drawing | Prescribed speed /64 | Moving, torque /32 | Cold forward /16 | Cold reverse /16 | Both drives /128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| weakest-31 | 64 | 31 | 11 | 5 | 111 |
| mean-30 | 64 | 32 | 11 | 4 | 111 |
| both-33 | 64 | 32 | 11 | 5 | 112 |

All 16 misses on step 33 exceeded the 8 nN support limit. Nine also violated the clearance requirement. Relative to step 33, weakest-31 lost a moving reverse start at position 7 and mean-30 lost a cold reverse start at position 5. Each also had one failure to settle. We counted all starts on both probes despite their static failures.

The [768 integrations](../reports/trim-drive.json) cover 384 distinct starts at two step sizes. The pass decisions agreed across step sizes. Repeating the full 260,064,000 steps in reverse group order reproduced every [launch record](../reports/trim-drive.json.gz) on the Spark. The speed drive prescribes a ramp from rest, while the torque drive applies a constant input. These results do not isolate the ramp as the cause of the difference.

## Did removing more carbon improve the design?

**Step 33 is the only drawing within the 90% budget that passed all eight static tests and all 64 speed-controlled starts.** It weighs 122,416.605 Da. That is 10.21% less than the solid-interior control and 4.19% less than Ring 94, the lightest qualifying regular pattern. Ring 90 still weighs less, but failed every static sign. [The comparison](../reports/trim-service.json) includes twelve original pairs and three trims. The later [chain transfers](trim-exchange.md) are separate.

| Mass budget | Lightest qualifying pair under speed control | Highest floor in pN nm | Pair setting the floor |
| --- | --- | ---: | --- |
| 122,000 Da | None | — | — |
| Ring 90, 122,328.156 Da | None | — | — |
| 90% of control, 122,701.651 Da | Step 33 | 1,015.43 | Step 33 |
| Unrestricted | Step 33 | 1,016.58 | Ring 96 |

The floor is the smallest mean resisting torque over all required starts and integration steps. None of these 15 drawings qualified for steady torque or for both drives. The primary entry, weakest-31, missed a static sign and therefore qualified for neither drive.

Step 33, Free 92 and Ring 90 passed exactly the same 112 starts. Taking the lower of the two torque measurements on each shared success and then averaging gave 1,024.75, 1,025.62 and 1,024.78 pN nm respectively. At 1.25 fs, the average brake work and supply on those starts were 45.34 and 56.49 eV for step 33, 45.56 and 57.12 eV for Free 92, and 45.48 and 56.98 eV for Ring 90. A lighter interior kept the same launches with a modest change in energy on this fixture. This test gives no bound on an unmeasured start or sustained operation.

[Can the same gear start both ways?](start-angle.md) tests whether setting the follower angle before release can prevent the directional misses at step 33.
