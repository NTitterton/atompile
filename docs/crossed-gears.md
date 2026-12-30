# Will a different interior change which teeth work?

One proposal in [Indexed Motion](indexed-motion.md) changed the cuts on individual teeth. At 925 pN nm its approximate contact model predicted 119 successful starts out of 128, against 111 for a repeated cut. That search used a single, light interior. Two other interiors had already passed [eight independent pushes and releases](service-loads.md) at 1,070 pN nm, with a different set of teeth.

Install the **same two tooth patterns on all three interiors**. Keep the axle spacing, shaft register, countergear and load fixed. An interior can change how a gear accelerates and how much it deforms. Test those effects separately.

## Decide what counts before testing

The [assignment](../configs/crossed-gears.json) fixes the selected pattern `2121011122020131` and the uniform `0000000000000000`. Digits 0 to 3 mean masks 451, 707, 835 and 899 in order. The digits run around the follower in the original H16 frame. Each cut removes 24 carbons and adds 20 hydrogen atoms **per tooth**. Changing the word changes placement, with exactly the same composition.

| Interior | How it was chosen | Mass of either new moving pair, Da |
| --- | --- | ---: |
| Free 92 | Lightest passing body with profile 963 at the middle service load | 125,494.117 |
| Ring 94 | Lightest passing repeated interior under the same conditions | 128,190.204 |
| Search 296 | Original body of the tooth search | 115,570.736 |

The two percentages refer to the **original search budgets**. Swapping the teeth adds 416.608 Da to each 963 parent. The design stage used only the earlier prediction and the existing static grades. Neither the direct launches at 925 nor the [motion of the original parents](service-motion.md) entered the choice.

For each body count how many of 128 start conditions pass on **both** integration steps. Take the difference between indexed and uniform teeth. The transfer test requires a strictly positive difference on **each** of Free 92 and Ring 94. A large gain on one cannot offset a loss or tie on the other. Search 296 is a control. Show reversals and the two drives separately.

## What stays fixed?

- Rebuild the original 963 bodies from the identified carbon sites and verify their old atom and bond digests. Map those sites through the original H16 numbering before making the new cuts. Verify the new 296 drawings against both earlier proposals.
- Check that the teeth preserve the body topology inward of 40 Å before the interior cuts. Check the entire exterior outside 32 Å after the cuts. Verify the moving mass, outer envelope, cap contacts, driver, shaft clearance and displacement of the center of mass. The 0.05 Å bound applies to the **change** from the intact structure. The absolute offset from the rotation axis is recorded separately.
- Recompute the eight rim supports and torque distribution on the actual atoms. Require identical supports, fields and exterior on all three bodies within a tooth pattern. The first sector contains 223 rim atoms instead of 219 with profile 963. The old static results cannot stand in for measurements on these teeth.
- Use the same two controls to estimate deflections from the carbon spring calculation. Mark extrapolation. Use the estimate only as a prediction check. No preloading, conditioning or reselection.

## Two different experiments

In the static test, minimize the unloaded follower, push at 1,070 pN nm on two opposite sectors, then unload. Start every signed direction from the same equilibrium. Require all eight directions to satisfy the [service protocol](service-loads.md), including solver and return checks. A stopped calculation receives no pass.

In the rigid test, use the original drawings. Run two drives, two directions, two initial speeds and sixteen tooth positions under a nominal 1,070 pN nm brake. Repeat every start at 5 and 1.25 fs. Check supply and support limits. Count the 1,536 launches once, then require agreement on an independent traversal in reverse block order. Compare delivered torque including zeros for failures. On common successes compare the work against the load and energy drawn from the supply.

For the joint ranking require all eight static passes and every start at both steps for the requested drive or drives. Report ties for the lightest qualifying pair and highest guaranteed mean output torque under 116,000, 126,000 and 129,000 Da. Show an empty result when no drawing qualifies. Compare the 963 parents separately. These tests do not model a flexing gear in continuous motion.

## Rebuild the assignment

Use the [project simulation setup](../AGENTS.md#checks) and installed reference parts. On a fresh checkout with a published plan, run

```sh
python scripts/workshop/crossed_gears.py verify
```

The `validate` mode computes the inputs without writing a plan. Use `record` only when the plan is missing.

The [locked plan](../reports/crossed-gears-plan.json) repeated exactly on the Spark. Each program has 4,832 atoms outside 32 Å. The hub contains 1,587 atoms across all six drawings. The rigid launches use the actual moment of inertia of each drawing.

| Interior | Follower atoms | Uniform spring estimate at 1,000 pN nm, mdeg | Indexed estimate, mdeg |
| --- | ---: | ---: | ---: |
| Free 92 | 10,485 | 30.99–33.92 | 30.99–33.94 |
| Ring 94 | 10,660 | 32.75–36.24 | 32.75–36.27 |
| Search 296 | 9,362 | 84.35–109.45 | 84.44–109.46 |

The estimate uses the calibration load of 1,000 pN nm. The later static test uses 1,070. All sixteen predictions for the search body extrapolate beyond the controls. None of the 32 others does. The wide gap between bodies and tiny gap between tooth patterns are predictions of the spring model. The atomistic tests can show whether that ordering holds.

## Repeat the two experiments

Give `LOADS` and `DRIVE` separate fresh private locations. Set `LIBRARY` to the pinned LAMMPS shared object. Use the same single-thread libraries and potentials as in [Service Loads](service-loads.md). The runners check the plan and simulation settings before measuring.

```sh
for phase in measure repeat verify
do
    python scripts/workshop/crossed_loads.py "$phase" --root "$LOADS" --library "$LIBRARY" --workers 2
    python scripts/workshop/crossed_motion.py "$phase" --root "$DRIVE" --workers 2
done
```

Run `record` before `verify` when creating new archives. Each launch block contains eight starts. For the two concurrent motion jobs on the Spark use `--start 0 --end 96` and `--start 96 --end 192` in each measurement pass. Verify the combined output without these flags. In each block reverse the order of the groups for the second traversal. In the static test reverse the ordering of the drawings, the four diameters and the signs.

The `check` commands below use the public measurements. They verify the stored records and scores. Repeating numerical integration or the energy minimizations requires the commands above.

```sh
python scripts/workshop/crossed_loads.py check
python scripts/workshop/crossed_motion.py check
```

## What can win a mass budget?

The [joint scorer](../src/atompile/crossed_scores.py) uses the total moving mass in millidaltons for comparisons. It looks up all eight compliance trials for that exact tooth and interior combination. A qualifying drive must pass **every requested start**. A missing measurement invalidates the score. A failed one rules out the drawing for that drive. Passing speed control alone is useful for an application with a speed controller.

For every start take the smaller measured mean output torque at the two step sizes. Take the minimum of those values over all required starts. This floor can win a budget only if the drawing also passes the static test. It describes the finite set of launches here. A different load or material model can change the result.

The report gives separate rankings for all six drawings, the four new combinations, their two profile 963 parents, and the last two groups together. It keeps exact ties and records a null value for any unsolved budget. Compare each parent to both tooth swaps. Also pair the two earlier drawings on body 296 with their own trials at the higher brake setting. Changes in delivered torque across different brake settings reflect the added load.

To rebuild the joint scores from the individual public receipts run `python scripts/workshop/grade_crossed.py check`. Run the four independent checks on the [925 pN nm proposals](indexed-motion.md), [service parents](service-motion.md), crossed loads and crossed motion before interpreting a new result.

## Which gears returned?

All 48 [signed load tests](../reports/crossed-loads.json) resolved and returned to their starting positions within tolerance. To pass, a gear also has to twist **between 20 and 40 millidegrees**. Each range below uses the deflection in the direction of the applied 1,070 pN nm load, across four opposing sector pairs and both signs.

| Interior | Uniform teeth, mdeg | Indexed teeth, mdeg | Within range, each pattern |
| --- | ---: | ---: | ---: |
| Free 92 | 33.66–36.90 | 33.57–36.92 | 8/8 |
| Ring 94 | 36.38–39.20 | 36.29–39.22 | 8/8 |
| Search 296 | 96.60–122.08 | 96.30–121.95 | 0/8 |

The same indexed teeth that worked well on Search 296 in a launch test can fit either of the two stiffer interiors without failing these static tests. Free 92 with either tooth pattern saves 2,696.087 Da over Ring 94 and leaves at least 3.08 millidegrees of headroom to the upper limit. Search 296 exceeds that limit even at its smallest deflection. The static result alone cannot tell us whether the launch advantage survives a change of interior.

## Did the launch advantage transfer?

**No.** The indexed pattern gained one passing start on Ring 94 and lost three on Free 92. The rule required an increase on both. The two patterns share the same mass on each body. Every drawing passed all **64 speed-controlled starts**. All changes in pass count came from the torque drive.

| Interior | Torque starts, uniform → indexed (of 64) | Gains | Losses | Pass both patterns (of 128) | Mean torque with misses counted as zero, uniform → indexed (pN nm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free 92 | 48 → 45 | 3 | 6 | 106 | 897.46 → 871.69 |
| Ring 94 | 46 → 47 | 6 | 5 | 105 | 881.88 → 887.99 |
| Search 296 | 48 → 49 | 4 | 3 | 109 | 895.13 → 901.86 |

The gain and loss columns matter even when the total barely moves. At starting positions **3, 14 and 15** the indexed teeth gained a reverse start from rest and lost the corresponding forward start on **every interior**. On Free 92 they also lost forward starts from motion at positions 7, 10 and 11. This breakdown follows the main comparison. It gives a direction and specific positions for a later design test.

### Work on the same successful starts

Only include launches that passed for both patterns at both steps. Average the lower of the two mean torque readings per launch. For work, show the brake and supply separately at 1.25 fs. Each cell gives uniform then indexed.

| Interior | Mean output torque (pN nm) | Brake work (eV) | Supply (eV) |
| --- | ---: | ---: | ---: |
| Free 92 | 1,027.34 → 1,025.35 | 46.04 → 45.96 | 58.40 → 58.75 |
| Ring 94 | 1,028.04 → 1,026.87 | 46.27 → 46.01 | 58.97 → 58.94 |
| Search 296 | 1,024.31 → 1,023.70 | 45.37 → 45.78 | 56.63 → 57.89 |

Even on Ring 94, where the indexed teeth won an extra start, they delivered slightly less mean torque on the 105 shared successes. Only one decision depended on step size across 768 starts. The indexed Ring 94 passed it at 5 fs and missed at 1.25 fs, so it gets no credit.

All 1,536 integrations finished and repeated exactly on the Spark, with 520,128,000 steps per traversal. The [summary](../reports/crossed-motion.json) includes all changes in both directions, and the [individual launch records](../reports/crossed-motion.json.gz) retain the support, clearance and settling checks. The change of position is measured in tooth pitches, using [the original register convention](../src/atompile/tooth_motion.py).

## What fits and what turns?

A 116,000 Da limit admits the Search 296 drawings, but both fail the static test. At **126,000 Da**, three combinations qualify with prescribed speed. They use the same irregular interior. Raising the budget to 129,000 adds three Ring 94 designs without changing either winner.

| Free 92 teeth | Pair mass (Da) | Static | Prescribed speed | Lowest mean output torque at prescribed speed (pN nm) | Steady torque |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Parent 963](service-motion.md#which-designs-started) | 125,077.509 | 8/8 | 64/64 | 1,015.41 | 48/64 |
| Uniform 451 | 125,494.117 | 8/8 | 64/64 | 1,016.60 | 48/64 |
| Indexed | 125,494.117 | 8/8 | 64/64 | 1,015.55 | 45/64 |

**Choose the parent for minimum mass.** Changing all the teeth to 451 adds 416.608 Da for a gain of 1.19 pN nm in the torque floor. It passes exactly the same launches as the parent. This gives the highest floor in the comparison. For any budget here, requiring all 64 torque starts or both motors leaves no qualifying drawing.

The differences are small. Checking each integration step separately after scoring gave the same winner. For Uniform 451 the minimum was 1,016.595 pN nm at position 2, forward from rest, at each step to three decimals. The largest change for a speed-controlled launch of that drawing was under 0.005 pN nm. This checks the chosen step sizes only. A model with moving teeth that can bend could change the ranking.

On the Search 296 control, raising the nominal brake from 925 to 1,070 pN nm moved the indexed pass count from 118 to 113 and the uniform pass count from 111 to 112. Those are direct measurements. The original search prediction of 119 for the indexed wheel used the lower brake and an approximate contact calculation.

[Joint grades, mass limits and changes from the parents](../reports/crossed-gears.json) · [Read one start or replay the entire comparison](gear-service.md)
