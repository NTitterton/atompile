# Can one irregular rim handle many installations?

A gear maker cannot recut every tooth when the shafts shift or the load reverses. The [earlier pattern game](whole-pattern.md#did-the-teeth-need-to-repeat) found 480 different opportunities to improve on a repeating tooth by optimizing for the average load. The gear could change between questions. Here the designer has to live with **one drawing across all conditions**. We want to know whether a shape that breaks symmetry can lower the **worst** cost at fixed mass.

[![The five selected teeth on the H16 follower with a view down each kind of tip. The largest squared torque error falls 2.40% and the mean rises 1.15% on the training grid.](../examples/assembly/five-teeth.png)](../examples/assembly/five-teeth.html)

[Open the offline comparison](../examples/assembly/five-teeth.html) from a local checkout. The [CPU table guide](fixed-tables.md) walks through a two-tooth repair on the measured grids. Toggle the edits at the five marked teeth and inspect all 32 combinations. The drawing uses the same 9,362 follower atoms as the calculation. At each highlighted tip the cut changes the sites occupied by two carbons and six hydrogens. The other eleven teeth and the driver stay fixed.

**The improvement did not transfer.** The five teeth in the picture lowered the largest cost by 2.40% in training. [On new settings](#did-the-five-teeth-transfer) the same design increased it by **10.85%**. Switch between the two grids in the offline comparison to see the reversal.

## What is held constant?

Use the same S8 and H16 shafts, the hollow `240317-refresh-296` follower and the four [equal-mass cuts](mixed-teeth.md#what-is-allowed-to-change). The pair weighs 115,570.736 Da including the hydrogen caps. Reject any of the 17,619 words that move the center more than 0.05 Å. Keep the same stationary rigid contact and equilibrium calculation. It treats the teeth as rigid. This measures one source of torque variation. Driving a load, energy efficiency, bending and long-term survival need separate tests.

Give the designer five nested choices.

| Longest allowed pattern | Permitted drawings before the balance check |
| ---: | ---: |
| 1 tooth | 4 |
| 2 teeth | 16 |
| 4 teeth | 256 |
| 8 teeth | 65,536 |
| 16 teeth | 4,294,967,296 |

For example, a pattern of length eight repeats twice. **Every larger class includes all shorter repeats**. There is no bonus for changing teeth. Break ties by the smallest base-four drawing in physical order. The least period of the winning word tells us how much freedom it used.

## What does the tester get to choose?

After the designer commits, the tester chooses a shaft displacement, one of eight rotational registers and one signed load. Take the input torque minus half the signed output torque at every angle. Compute the mean square, **then** take the largest cost over the tester's choices. Retain the original missed-pose cost of 6,000 squared and clip individual errors to ±3,000 pN nm before squaring. Report the penalties and failures. Lower cost is better.

Use all 2,432 conditions in [Whole Pattern training](pattern-tables.md). There are eight displacement pairs, eight registers and 38 signed torques. Each setting uses the original 256 angular samples. Fit one gear to this entire grid. Repeat as a secondary exercise with the register known in advance, yielding eight fixed gears per class. In neither exercise does the design change with load or displacement.

**Primary test.** Subtract the worst cost of the best single repeated tooth from the worst cost of the unrestricted design on a new grid. A negative result favors the unrestricted design. Designate each winner from training alone. Report all five classes even if cheaper, simpler patterns win. Also show overall mean cost, the location of the largest loss and what would change if the register were known.

The [test plan](../configs/fixed-rim.json) uses eight other displacement pairs on or just inside the same tolerance ellipse, 36 signed torques from ±719 to ±1,144 pN nm in steps of 25, and all eight registers. These 2,304 settings interpolate within the known machine family. The two new angular grids sample 1/4 and 3/4 of a training interval past each old angle. Average across all 512 samples for one cost. Use the complete gear geometry at every sample. Publish the drawings before starting any test evaluation. Recompute the full grid in a second process on the Spark.

## How can we check the worst case?

The [search](../src/atompile/fixed_rim.py) works with integer squared ticks. Start with the single setting that was worst for sixteen zeros. Optimize against that setting and test the winner against **all** settings. If the full-grid score is higher, add the new worst setting and repeat. At each step the best cost on the restricted tester list is a lower bound on the full optimum. The score of that drawing on the complete grid is an upper bound. Stop at equality. This also fixes the smallest tied word, since no smaller full-grid winner could do worse on the restricted list.

For each restricted list, check every repeated pattern directly up to period eight. For the free rim, each contact cost depends on at most four consecutive teeth. Keep the first three cuts to account for the seam, and the last three to decide the next window. Work backward to find the smallest remaining cost for each tester choice in isolation. Even if those best endings differ, their largest lower bound still applies to every completion of the partial gear. We also use the rounded-up average for pairs of conditions. An average cannot exceed the maximum.

Use complete balanced drawings to put a ceiling on the search. Skip a group of endings only if its bound and smallest possible word rule out improving that ceiling. Check balance at the leaves. Count all skipped groups by size and require the total including visited leaves to equal 4,294,967,296. Reversing the direction of the search must give the same sequence of challenges and the same word at every step. Finally, sum each winner's original signed errors independently of the four-tooth tables.

## Reproduce the search

Install the [simulation dependencies](../AGENTS.md#checks) and download the [Whole Pattern training data](pattern-tables.md). Only the training panels and balance exclusions enter the optimization. To write new records use `--record` with fresh result paths first. The command below checks the published records in the opposite traversal order.

```sh
python scripts/workshop/fixed_rim.py --archive artifacts/experiments/whole-pattern --verify
```

## What did the training search choose?

**Five teeth in one region broke the symmetry.** The fixed winner `3000000000033303` changes teeth 11, 12, 13, 15 and 0. The positions wrap around at the seam. Even with an eight-tooth pattern available, the best shorter repeat used cut 0 everywhere. As usual, the digit specifies which row to omit. It does not remove the tooth.

| Longest allowed pattern | Worst cost with one fixed gear | Worst cost with a gear per register |
| ---: | ---: | ---: |
| 1 | 46,586.63 | 46,586.63 |
| 2 | 46,586.63 | 46,586.63 |
| 4 | 46,586.63 | 46,586.63 |
| 8 | 46,586.63 | 45,126.01 |
| 16 | **45,470.38** | **42,936.62** |

Costs are in (pN nm)². Both columns maximize across the entire training grid. With one gear, the free rim reduced the worst cost by 2.40%. Both the repeated and free winners were worst at register 5 under −1,150 pN nm with 0.300 Å extra axial offset and no change in shaft spacing. All eight settings in the final lower-bound calculation used this same load.

The [45 decisions](../reports/fixed-rim-designs.json) reduce to 20 distinct drawings. Both search directions agreed on every [challenge and intermediate drawing](../reports/fixed-rim-proof.json.gz). We also checked 10,640 costs directly from the signed training readings. The result on fresh settings is a separate test.

## Which of the five teeth matter?

After fitting, before the new measurements, we added a separate diagnostic. Start with the repeated tooth and apply every subset of the changes at teeth 0, 11, 12, 13 and 15. This gives 32 drawings including the endpoints. Check that each satisfies the original mass and balance limits. Report the consequences of removing each change from the winner and of making that change alone. The remaining combinations can reveal interactions and shortcuts. **Keep the committed winner even if another subset beats it.**

Each test uses a full, physically assembled gear. Check atoms, mass, center shifts and surface codes for every drawing before measuring it. During evaluation, reuse the force and torque from atoms that all drawings share. A point is safely out of contact if its distance to the opposite axis exceeds the opposite radius plus the 10.2 Å force cutoff and its greatest possible displacement across the lag sweep. We use arc length as a conservative bound. Keep minimum clearance separately. Find the stationary response only after combining the contributing fields for the chosen cuts, including the rim material common to all versions. The interior stays beyond the cutoff.

Compare this calculation to the direct full-assembly evaluation. For each committed design at each installation take eight angles spread around the rotation, four from each grid. For each additional diagnostic drawing take one angle per installation. Check all 36 loads. Require the same failure code and at most one tick (0.001 pN nm) difference for a numerical error. Also repeat **all** readings in a second process on the same host, reversing angle and load order. Require exact agreement of every signed tick.

## Run the new grid

Start from the published drawing file. The first verification builds all geometries and checks the [registered test settings](../configs/fixed-rim.json) without evaluating them. Use `plan --record` in place of `plan --verify` when creating a fresh roster. Run from a checkout with the [native contact kernel](../AGENTS.md#which-native-code-do-i-need) built. This study checks the kernel identity.

```sh
fixed_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
fixed_grid() { python scripts/workshop/fixed_rim_measures.py "$@"; }
DESIGNS=$(fixed_digest reports/fixed-rim-designs.json)
fixed_grid plan --verify --designs "$DESIGNS"
PLAN=$(fixed_digest reports/fixed-rim-plan.json)
fixed_grid measure --designs "$DESIGNS" --plan "$PLAN" --workers 2
fixed_grid repeat --designs "$DESIGNS" --plan "$PLAN" --workers 2
```

The [roster](../reports/fixed-rim-plan.json) contains 49 distinct geometries. At the committed mounting the free winner's follower sweeps 108.515 Å across its atom centers. Its total change in center position is 0.04333 Å under the 0.05 Å limit. The fixed and register-specific choices give 280 distinct installation and drawing pairs. Adding the diagnostic brings that to 2,192, giving 40,402,944 signed readings and 149,472 direct checks per pass.

To distribute the run, add matching `--start` and `--end` values for each measurement and its repeat. Use disjoint intervals covering sites 0 through 63. The last index is exclusive. After both passes, compare the full grid to the published outcome tables with the commands below. On a first run substitute `--record` for `--verify` before verifying.

```sh
fixed_grid pack --verify --designs "$DESIGNS" --plan "$PLAN"
fixed_grid check --designs "$DESIGNS" --plan "$PLAN"
```

The last check replays the scores from the 36 measured costs per drawing and site. It can run without the simulator. Checking every signed response also needs the binary grids.

## Could a designer find the five edits one at a time?

**Each change alone made the worst case worse. Removing any one from the five made it worse too.** This is a result on the training grid. We chose these five positions after seeing the winning drawing. There may be other paths that change unrelated teeth or add and later reverse an edit.

| Tooth | Change in worst cost when added alone | Change when removed from all five | Helps in how many of 16 contexts? |
| ---: | ---: | ---: | ---: |
| 0 | +128.86 | +200.73 | 13 |
| 11 | +866.45 | +928.02 | 10 |
| 12 | +2,475.13 | +2,097.39 | 12 |
| 13 | +1,301.56 | +1,001.59 | 9 |
| 15 | +760.52 | +219.56 | 13 |

Each context fixes the four other choices and compares cut 3 with cut 0 at this position. Positive cost changes are worse. Across all 32 drawings the training panels supplied [19,922,944 signed readings](../reports/fixed-rim-training.json). None were missing or clipped. The average over the 2,432 settings rose from 31,274.81 to 31,633.27 (pN nm)², a 1.15% cost increase in exchange for a 2.40% improvement in the worst case.

Try all 120 orders of making the five changes once. Even the gentlest path rises at least 494.15 (pN nm)² above the starting cost. Allow two changes together and there is a strictly improving path.

| Change since previous row | Worst cost in (pN nm)² |
| --- | ---: |
| Begin with one repeated tooth | 46,586.63 |
| Change 11 **and** 15 together | 46,577.51 |
| Add 12 | 46,299.55 |
| Add 13 | 45,671.11 |
| Add 0 | 45,470.38 |

A [follow-up across the whole rim](distant-teeth.md) allowed every tooth to change in either direction. None of the 48 single changes helped at the start. Exactly one of 1,080 pair changes helped. [Try finding it from five settings](../examples/assembly/tooth-puzzle.md).

### Does the tester simply choose a different load?

The tester changed the worst setting for each single edit. That can make even independent edits appear to interact. We checked this by adding changes in two orders.

1. Add the five individual differences in **worst** cost. This predicts **+5,532.53**.
2. Add those differences **at each fixed setting**, then take the worst setting. This predicts **+4,598.19**.
3. Measure the five changes together, then take the worst setting. The actual difference is **−1,116.25**.

The second prediction allows the tester to switch settings. It still gets the sign wrong. The effects interact within a setting. The cost already includes the stationary response, squaring and averaging. These observations alone cannot identify the physical cause.

We then used all ten pair measurements at each setting. For each pair subtract the two single effects and the starting cost from its measured cost. Add these corrections to the second prediction. This picked the right drawing out of 32 and recovered the difference at the maximum. It missed 1,128 of 77,824 individual costs by up to 0.0007 (pN nm)². Including all three-way terms recovered every integer cost. These are [descriptive results](../reports/fixed-rim-interactions.json) for these five positions. The search over all 16 teeth made no such approximation.

Use the same [inclusion and exclusion calculation](../src/atompile/tooth_interactions.py) on the new grid as a secondary check. Record the largest absolute residual, the count of nonzero residuals and the excess measured cost of the drawing selected by each approximation. Count single-edit paths and find the smallest block size allowing strict improvement. We keep the original endpoints even if the new grid favors a different subset.

### Reproduce the training diagnostic

Use the Whole Pattern archive as above. Replace `--verify` with `--record` on the second command when writing the files for the first time. Omit `--verify` on the first command to record its results. Verification of the interaction report re-reads the signed panels instead of the four-tooth cost tables.

```sh
python scripts/workshop/fixed_rim_view.py --archive artifacts/experiments/whole-pattern --verify
python scripts/workshop/tooth_interactions.py --archive artifacts/experiments/whole-pattern --verify
```

The page stores atomic coordinates rounded to 0.002 Å and the measured costs. Its builder checks all 32 complete bonded graphs before rounding. To verify the public copy, use the shell function `fixed_digest` defined above.

```sh
RESULT=$(fixed_digest reports/fixed-rim.json)
python scripts/workshop/tooth_interactions.py --result-sha256 "$RESULT" --verify
python scripts/workshop/fixed_rim_view.py \
  --training-sha256 "$(fixed_digest reports/fixed-rim-training.json)" \
  --result-sha256 "$RESULT" --verify
```

## Did the five teeth transfer?

**The repeated tooth won at all eight new displacements.** Compare the largest cost across registers and loads at each displacement. The five changes increased this cost by 2,792.74 to 5,092.92 (pN nm)². Grouping by register instead gave the same winner in every group. Individual settings within a group can still favor the edits.

The [two committed designs](../reports/fixed-rim-designs.json) were `0000000000000000` and `3000000000033303`. When the register was known, each row of the last two columns used its own set of eight committed designs. Each column reports squared torque error in (pN nm)² over 2,304 settings. The worst case is the primary metric. Lower values are better.

| Maximum period | Fixed, worst | Fixed, mean | Known register, worst | Known register, mean |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 41,023.22 | 30,988.16 | 41,023.22 | 30,989.03 |
| 2 | 41,023.22 | 30,988.16 | 41,023.22 | 30,989.03 |
| 4 | 41,023.22 | 30,988.16 | 46,712.30 | 31,783.71 |
| 8 | 41,023.22 | 30,988.16 | 46,267.70 | 32,921.57 |
| 16 | **45,474.31** | 32,935.26 | **45,250.86** | 33,015.94 |

The unrestricted fixed design cost 4,451.10 more at worst (+10.85%) and 1,947.09 more on average (+6.28%). Choosing by register still cost 10.31% more at worst. The 16-tooth design’s maximum changed very little between studies, from 45,470.38 to 45,474.31. Most of the reversal came from the reference gear’s lower measured maximum.

Both fixed designs reached their maximum at register 4. The repeated pattern’s worst setting had 81.481 Å spacing, −5.456 Å axial offset and +1,144 pN nm torque. The free pattern’s worst had 81.417 Å spacing, −5.584 Å axial offset and −1,144 pN nm torque. The training grid used different displacements, angular samples and torques. We cannot tell which of these mattered most from the two endpoints.

The [full results](../reports/fixed-rim.json), [per-setting costs](../reports/fixed-rim-costs.json.gz) and [verification of both passes](../reports/fixed-rim-grids.json) cover 40,402,944 signed readings each way on the Spark. All 149,472 checks against full-assembly evaluation agreed to the last recorded tick. Neither fixed design missed a pose or incurred a clipping charge.

### Would another subset have worked?

No subset beat the repeated tooth on the new grid. The committed five edits placed 22nd of 32 by worst cost. Each change on its own still made the maximum worse. Removing an edit from the full set now helped in three cases.

| Tooth | Change in worst cost when added alone | Change when removed from all five | Helps in how many of 16 contexts? |
| ---: | ---: | ---: | ---: |
| 0 | +678.51 | −164.69 | 0 |
| 11 | +3,497.64 | +1,184.03 | 8 |
| 12 | +4,642.01 | +857.46 | 8 |
| 13 | +1,910.51 | −237.14 | 4 |
| 15 | +883.60 | −652.61 | 0 |

The [second interaction check](../reports/fixed-rim-transfer.json) predicted a cost increase of 11,612.26 by summing the five separate changes to maxima. Adding the effects **within each setting** before taking a maximum reduced that prediction to 8,761.68. Adding the ten pair terms recovered the observed maximum and correctly selected the repeated tooth. It still missed 952 of the 73,728 individual costs, with maximum error below 0.00033 (pN nm)². Including three-way terms reproduced every integer cost.

This answers a question about the five edits selected from training. An unrestricted optimizer could choose different edits if given the new measurements. A new design would need a further test.

## Which change reversed the result?

This retrospective experiment starts after both scores were public. Keep the repeated tooth (`0000000000000000`) and all five edits (`3000000000033303`) fixed. No new search. Cross the following choices to form eight comparisons.

| Factor | Original | Fresh |
| --- | --- | --- |
| Shaft placement | Eight training offsets, each at eight registers | Eight new offsets at the same registers |
| Load | 38 signed torques from ±700 to ±1,150 pN nm | 36 signed torques from ±719 to ±1,144 pN nm |
| Angle sampling | 256 angles at phase 0 | 512 angles combining phases 1 and 3 |

The [measurement](../src/nanollm/workshop/rim_cross.py) takes 1,024 equally spaced readings per signed load across a complete follower turn. Phase `p` uses every fourth reading starting at `p`. For comparison, report each phase separately, including phase 2, and the full grid. **Average the squared errors over the selected angles before taking the maximum across all settings.** The primary comparison is the edited maximum minus the repeated maximum. A negative gap favors the five edits.

The [scorer](../src/nanollm/workshop/rim_cross_scores.py) reports the changes along all six possible orders of switching the three factors. Averaging each factor's step over those orders divides the observed difference among the three. The result is descriptive. A new load set changes the load endpoints as well as the spacing relative to the previous set. Angular sampling changes phase and density together. The separate phases help check the effect of density.

Reproduce both original cases against the signed [Fixed Rim tables](fixed-tables.md). Both gears must match every tick in those cases. Run all measurements twice, reversing site, angle, gear and torque order in the second pass. Compare both gears with full assemblies at one sample per phase, site and signed load. Allow at most one tick (0.001 pN nm) of numerical difference and require identical stop codes.

```sh
script=scripts/workshop/cross_rim.py
python "$script" measure --root "$WORK/cross" --workers 2
python "$script" repeat --root "$WORK/cross" --workers 2
set -- --root "$WORK/cross" --archive artifacts/experiments/fixed-rim
python "$script" record "$@"
python "$script" verify "$@"
python "$script" check
```

Use a fresh output directory and a checkout without the two destination reports to record new results. For a published run the last command needs only the checked-in files.

### The ranking follows the angle samples

On the original shaft placements and loads, changing only the angles turned a win of 1,116.25 into a loss of 4,420.82 (pN nm)². Changing both the placement and load sets while keeping the original angles still gave a win of 971.71. The same pattern holds in all four rows. Here a negative entry means the edits helped.

| Placement | Loads | Original phase 0 | Phase 1 | Phase 2 | Phase 3 | Fresh phases 1 + 3 | All four phases |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Original | −1,116.25 | +2,445.54 | +1,214.86 | +1,668.47 | +4,420.82 | +4,198.56 |
| Original | Fresh | −1,094.19 | +2,420.46 | +1,210.59 | +1,666.49 | +4,403.81 | +4,178.28 |
| Fresh | Original | −993.29 | +1,974.47 | +1,161.84 | +1,742.04 | +4,469.75 | +4,101.20 |
| Fresh | Fresh | −971.71 | +1,958.72 | +1,157.66 | +1,740.05 | +4,451.10 | +4,081.77 |

Each separate phase uses the same number of angles. Even shifting by one sample on the 1,024-point grid was enough to reverse the ranking. Combining phases can give a larger gap because each design's worst setting can move. Taking the mean of the four gaps would answer a different question.

Of the 5,567.35 change in the gap between published endpoints, the six-order average assigns 5,480.13 (98.4%) to angular sampling, 85.32 to placement and 1.90 to load. The angle contribution consists of a 5,389.68 drop in the repeated gear's maximum and a 90.45 increase in the edited gear's maximum. These proportions describe these two designs and these grids. The [separate search at several angular resolutions](angle-transfer.md) checks how to choose new edits.

The [crossed results](../reports/rim-cross.json) and [phase sums](../reports/rim-cross-phases.json.gz) cover 19,398,656 signed readings per pass. Both orders agreed. All 3,604,480 readings in the two original studies matched their archived values. All 75,776 full-assembly checks matched exactly.
