# Does every tooth have to be the same?

All our [earlier tooth cuts](shape-budget.md) repeated one instruction around a rotor. That forced sixteen nominally identical edits on H16, even though the CAD positions and the material supporting the teeth vary around the wheel. What if we give each tooth a choice? We found four cuts with identical mass, swept diameter and thickness. That gives **4,294,967,296 patterns** on a single indexed follower.

**4,294,949,677 patterns meet the geometric and balance checks** with the selected interior. We counted them by decomposing the drawing. This number says nothing about how many of the patterns will turn, or whether an irregular surface will be useful.

[![The hollow follower, with four equal-mass options for tooth eight. The input torque error is lowest for cut 3.](../examples/assembly/patterns.png)](../examples/assembly/patterns.html)

[**Change a tooth yourself**](../examples/assembly/patterns.html). Open the file locally, choose tooth 8 and switch from cut 3 to 2. At 14.625 driver pitches the error changes sign and grows. The mass stays exactly the same. The angle plot shows the two signs of the applied load separately. Changing the cut updates all 512 stationary responses. The [editor](../scripts/workshop/pattern_view.py) needs no network or simulation program.

## What is allowed to change?

Use [Tom Moore’s original S8 and H16](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), with the same shaft frame, driver, ratio, mounting and caps as the [Five Loads](five-loads.md) study. Hollow the follower exactly as in [lightweight design 296](lighter-gears.md). We chose this body after its original load and recovery test. Its new teeth still need to be assessed.

Each mask removes both flank rows and three of the four rows named upper and lower. Row names refer to the original local surface directions. Paths can overlap within a tooth. We delete each selected carbon only once.

| Code | Mask | Which row is omitted from the cutting program? |
| --- | ---: | --- |
| 0 | 451 | lower+ |
| 1 | 707 | lower− |
| 2 | 835 | upper+ |
| 3 | 899 | upper− |

A pattern has sixteen such codes, starting with tooth 0 of the original aligned drawing. For instance `0123012301230123` repeats a four-tooth pattern. Rotating the pattern to a different tooth can change which carbon sites are removed. Treat those as separate possibilities.

Every finished follower has 9,362 atoms. All pairs have a moving mass of **115,570.736 Da** and a swept box of **16.9704 × 10.8515 × 4.8444 nm** measured at atom centers. The pair weighs 416.608 Da more than design 296 with mask 963. The four repeated shapes and all the mixed shapes are exact mass matches to each other. They do have slightly different moments of inertia.

## How can we check four billion drawings?

Compare the four uniform drawings. Exactly 9,170 atoms and 13,581 bonds form a shared, connected subgraph. Each tooth supplies one of four groups of 12 additional atoms, two carbons and ten hydrogens. There are 96 distinct attachment sites. Each connects to just one tooth’s variable region and has the same number of bonds into it under all four choices.

The [geometry checks](../src/nanollm/workshop/mixed_teeth.py) verify that the carbon sets for different teeth are disjoint and have no bond between them. No variable atom is closer than 14.895 Å to a variable atom of a different tooth, even across alternative choices. Thus selecting an option cannot create a new cross-tooth cap collision, disconnect the common core or change the degree of a shared site. The farthest radial and axial sites are common to all options. We still reconstruct and check each submitted design, including regenerated hydrogens, against its expected positions and element counts.

We restrict the **lateral movement of the center of mass** to 0.05 Å at each editing step. The intact drawing already has a small offset from the shaft. The displacement from that drawing and the final offset from the shaft are different quantities. This study also imposes the same 0.05 Å limit on the combined change from intact to finished.

- Since each option has equal mass, sum the differences in first moment for the sixteen teeth. Taking separate bounds on the x and y components gives upper bounds of 0.018525 Å for the tooth edit and 0.037761 Å for the subsequent interior change.
- For the combined change, enumerate the 65,536 possibilities on each half and sort the second half by x. For a fixed first half, the total x displacement is always positive. Use the largest possible absolute y to exclude all second halves that cannot exceed the limit. This leaves 1,547,614 pairs for direct comparison, including a numerical guard band.
- Of those, 17,619 exceed the limit. The maximum change is 0.050176 Å. We checked that extreme again on the complete drawing. No decision falls within 0.0000000001 Å of the cutoff.

Counting assignments by tooth index is useful because the installation and tooth register are fixed. These are neither distinct materials nor independent experimental samples. They are alternative patterns on the same lattice.

## Reproduce the count

The [inventory](../reports/mixed-teeth.json) fixes the original carbon paths for each mask at each tooth, all four repeated controls, the balance count and a digest of the excluded pattern IDs. Encode the codes in base four, most significant tooth first. Sort excluded IDs and digest their concatenated unsigned 32-bit little-endian encodings.

```sh
python scripts/workshop/mixed_teeth.py --verify
```

The drawings derive from the [same two CAD files](shape-budget.md#check-the-numbers). Retain the [original license](../third_party/Diamond_Machine_Parts.LICENSE). The spring, equilibrium and motion tests have separate assumptions. A favorable contact geometry alone cannot demonstrate strength or a functioning machine.

## Do independent teeth smooth the input torque?

For this comparison we hold the S8 driver at 256 evenly spaced angles over two turns. The H16 follower makes one nominal turn. At each angle we apply a constant output torque of +925 or −925 pN nm. If this were a perfectly smooth, lossless reduction at the intended 2:1 ratio, we would need +462.5 or −462.5 pN nm at the input. At a single pose the contacts can require a very different torque.

The [plan](../configs/mixed-teeth.json) fixes 512 stationary tests per pattern, covering both load signs. Use the original spacing of 81.5 Å, axial offset −5.75 Å and register 5. Permit a separate small change in the follower angle at each pose.

1. With 701 possible lags from −0.35 to +0.35 tooth, stay in the connected range around zero with acceptable separation and energy. Select the lowest potential energy including the work of the applied torque. Require a stable torque balance near this point. Interpolate the zero of net follower torque between adjacent grid points.
2. Count a miss if a pose has no acceptable equilibrium, the normalized separation falls below 0.62, the lag exceeds 0.30 tooth or the support force exceeds 8 nN. Minimize misses first. Among designs with the same number, minimize the sum of squared input torque errors at successful poses. Round the signed error in thousandths of a pN nm first. Resolve ties in ascending order of the sixteen codes.
3. Compare the best repeated tooth with the best repeating pairs, groups of four, groups of eight and unrestricted pattern. An unrestricted pattern can still be regular. Require every submitted design to meet the balance test above. Keep all four uniform controls.
4. Fix the submissions. Check them on the complete drawing and on two finer angle grids. Also rotate and reverse the winning instructions, and put each of its teeth back to the best repeated cut in turn. This distinguishes gains that depend on the locations of specific teeth from gains that survive reordering.

### How can the search cover that many possibilities?

For fixed angles, [the rigid contact solver](../src/nanollm/gears/contact.c) sums terms between one atom on each gear. Split the follower into the common part and one small group per tooth. Add energies, forces and torques. For separations keep the minimum. Any tooth whose four possible groups are all beyond the cutoff at every sampled lag has no effect on that input angle. A table for a few neighbouring choices can therefore represent that pose for every full pattern.

Find the minimum of the sum of those local costs around the closed ring. Keep links across tooth 15 and tooth 0. This optimization targets the finite contact grid. A finer grid, another material model or a different objective could change its winner.

### Will it run?

An equilibrium may jump between two positions as we turn the driver. At speed the gears have inertia and the brake acts in proportion to speed. To test whether the same designs transmit motion, we will use the [Five Loads launch requirements](five-loads.md#which-starts-must-pass) at 925 pN nm and all **sixteen** starting pairs of teeth. One installed configuration must handle both directions, from motion and from rest. Test both motor types and two integration steps. Score the change in the number of starts passing at both steps relative to the best uniform pattern chosen by the stationary test.

The light core comes from a previously passing static test with different teeth. Passing the new contact or motion checks would leave elastic performance under simultaneous contact and load open.

## How to repeat the stationary search

The [table builder](../src/nanollm/workshop/tooth_loading.py) retains the measured signed error as an integer or records why that angle failed. At an input angle it samples both signs on the same contacts. The zero-lag grid point is exactly zero. The first energy minimum and both immediate neighbours must be in the connected seat. The two neighbouring torques must bracket zero with the restoring sign. Use the interval between the minimum and its neighbour on the side of the torque zero. Require strictly decreasing net torque across that interval. Interpolate lag and all eight contact readings, including the force components, then compute the support norm. The two angular signs share this rule.

The [ring solver](../src/atompile/tooth_patterns.py) represents one input angle by a table. `teeth` gives its ordered tooth indices. `ticks` contains two lists in positive then negative load order. Each list is in base-four assignment order, last index varying fastest. To select an allowed period, identify sites with the same index modulo that period, retaining repeated uses of a site within the same table. Include an integer contribution to the pattern ID for each independent choice.

For each digit, add the terms that use it and minimize over that digit for every assignment of the remaining neighbours. Keep the resulting table. It contributes exactly the best possible sum on the eliminated part for each fixed boundary. Terms joining both ends of the ring remain in that sum. With the last digit gone, the constant gives the minimum number of misses, loss and pattern ID. All three sums use arbitrary-precision integers.

If the minimum fails the balance check, divide the remaining possibilities by the first code that differs from it. Solve each of those disjoint problems with its required prefix and take the lowest remaining score. Repeat as needed. Small exhaustive examples exercise wraparound, rejection, equal scores and periods up to eight.

Build [the checked contact library](../AGENTS.md#which-native-code-do-i-need) before running the survey. Allow space for the compressed table and report. For a new measurement, give two new paths to `--terms` and `--summary` and use `--record` before `--verify`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/tooth_loading.py --verify
```

### How many local loads were needed?

At 240 angles exactly three teeth had a variable region within interaction range for some code and lag. At the remaining 16 angles two teeth did. This counts only the **variable atoms**. The shared material on the entire drawing contributes at each angle. The broader initial estimate counted teeth that might enter range based solely on their distances to the driver axis.

There are $2(240 × 4^3 + 16 × 4^2) = 31,232$ local readings. All had a valid stationary solution at this resolution. Every assignment to the sixteen teeth uses two entries per angle. The whole [library](../reports/tooth-loading.json.gz) fits in 37,569 compressed bytes, plus the [report](../reports/tooth-loading.json). Both builds on the Spark agreed.

The [selection](../src/nanollm/workshop/tooth_patterns.py) uses both elimination orders on that same library. For periods 1 through 8 it also sums every entry for every repeated pattern, sorts the results and checks the minimum directly. The finished drawings must pass the carbon and cap checks and retain the expected inertia and identity in later tests. Use the SHA-256 of the table report to repeat that calculation.

```sh
python scripts/workshop/tooth_patterns.py --seal 9b45119b519bde5d5bafa5d504ec525f0c99d7f1466c44b1a554177a90dad151 --verify
```

## Did a repeating pattern win?

**No.** On the original grid the lowest error came from `3010100233132320`. It uses all four tooth cuts, weighs the same as the repeated controls and has no shorter repeat. Its lateral center of mass moved 0.044123 Å relative to the intact gear. No balance exclusion was needed at the optimum in any family.

Here we show the root mean square of the signed errors over 512 stationary load tests in pN nm, after rounding each error as specified. The [submissions](../reports/tooth-patterns.json) keep the unscaled sums of squares and the atom identities. The search selects the **best uniform control** before making the main comparison.

| Allowed repeat | Selected code string | RMS error, pN nm |
| ---: | --- | ---: |
| 1 | `0000000000000000` | 177.685 |
| 2 | `0000000000000000` | 177.685 |
| 4 | `0010001000100010` | 177.672 |
| 8 | `3313100033131000` | 175.276 |
| 16 | `3010100233132320` | 172.199 |

Allowing all sixteen instructions reduces the error by **5.486 pN nm, or 3.09%**, on this specific grid. Uniform codes 1, 2 and 3 give 177.757, 192.054 and 188.525 pN nm. Circularly shifting the winning instructions one tooth left gives 206.097. Reversing them gives 191.552. Both keep the counts of each tooth shape unchanged. The result depends strongly on **which tooth gets which cut**. It would be premature to credit a general advantage to irregular gears.

Resetting just tooth 9 to code 0 raises the RMS error by 2.473 pN nm. Resetting tooth 4 raises it by only 0.009 pN nm. These are separate interventions, each starting from the same full pattern. A pose can involve several editable teeth, so their effects need not add.

We fixed 28 named entries. They correspond to 21 different drawings including the lighter mask 963 control. Ten drawings are scheduled for launch tests. The remaining eleven are single-site changes. All submissions meet their geometric requirements. Direct full-contact calculations and motion will reuse the submitted codes without re-optimizing.

## How to check all 21 drawings

Rebuild each finished pair from its carbon and hydrogen sites and use the full contact solver. At 16 driver positions per pitch, compare the actual rounded torque error or failure reason at each pose and load against the corresponding local table entry. Record discrepancies. Keep the selected design even if results differ.

For the finer grids, sample 1,401 lags. Starting with the same minimum and stable local bracket rule, bisect the adjacent interval 32 times. Each midpoint requires a fresh contact calculation with the whole drawing. Evaluate forces and torques once more at the final lag. The 32 positions per pitch are the even-indexed points of the 64-position grid. The two grids share measurements. We count their results separately to show sensitivity to the angular resolution.

The [full scan](../src/nanollm/workshop/tooth_scan.py) stores the failure reason, angular lag, input torque in pN nm, integer error, minimum normalized separation, support force in nN and residual follower torque in pN nm. Each angle gives positive then negative output load. The compressed records skip the intermediate grid, which can be recovered without rounding.

```sh
for stage in --record --verify --collect --check
do
    python scripts/workshop/verify_teeth.py --workers 2 "$stage"
done
```

Use `--check` on its own for a published archive. For a fresh calculation use a new `--root`, `--summary` and `--readings`. The two measurements must agree at every recorded point before collecting.

## How to measure an actual turn

The stationary search uses a constant applied torque and holds the input at each angle. The launch tests use a viscous brake and integrate the motion. We keep each gear rigid and attach the same motor and brake as in Five Loads. No feedback from these launches enters the search.

The starts are indexed by $j$, the number of nominal pitches advanced, from 0 through 15. After eight pitches the driver returns to its original position. The follower still has half a turn left. Request driver index $j$ modulo 8 and follower register $5-j$ modulo 16. We checked each shifted start against the coordinates obtained by directly advancing the original full pair. Register codes 5 and 13 in the raw inputs describe the two halves of this single installation. Neither is a choice for the optimizer.

- [Measure all starts](../src/nanollm/workshop/tooth_motion.py) twice in separate processes. Verify request, timestep, duration, motor, work, supply and every failure flag against the registered [Five Loads rules](five-loads.md#which-starts-must-pass).
- [Count](../src/atompile/tooth_motion.py) a start if it passes at **both** steps. The main comparison covers 128 starts per drawing with a separate breakdown by motor. A change in the total can hide the loss of a previously good start. Keep gains and losses separately, indexed by start number, motor, direction and initial speed.
- On starts that both designs passed at both steps, report mean delivered torque for each step and the mean of their within-start lower values. Leave this empty when no starts match. A torque floor over the entire service requires every start to pass.

```sh
for part in measure repeat pack verify check
do
    python scripts/workshop/tooth_motion.py "$part" --workers 2
done
python scripts/workshop/grade_teeth.py --verify \
    --stationary "$(shasum -a 256 reports/tooth-scan.json | cut -d' ' -f1)" \
    --motion "$(shasum -a 256 reports/tooth-motion.json | cut -d' ' -f1)"
```

Use the first four stages in a fresh workspace with new output paths. With published results use just `check` and the grading command. When producing new grades, run that command with `--record` first.

[Try another pattern](gear-rims.md#try-a-pattern-from-the-checkout) or inspect which original sites each new hydrogen cap replaces.

## How common is a better pattern?

**Only 0.8711%** of the balanced assignments beat the best repeated tooth on the original stationary grid. This is an exact count for this finite objective. It describes uniform sampling of assignments by tooth index. There is no reason to expect an evolutionary search to sample uniformly.

| Reduction in RMS error vs. the best repeated tooth | Balanced patterns | Of those, patterns with no shorter repeat |
| --- | ---: | ---: |
| Any strict improvement | 37,414,164 | 37,413,633 |
| More than 1% | 5,246,740 | 5,246,708 |
| More than 2% | 262,822 | 262,822 |
| More than 3% | 256 | 256 |

This is an exploratory analysis after selection. A pattern allowed sixteen independent cuts is extremely likely to have no short repeat in the first place. Of 4,294,949,677 balanced assignments, only 65,536 have a shorter repeat. The useful comparison is with the best drawing achievable at each repeat length.

### Eight locations matter for the last fraction of the gain

Exactly 256 balanced assignments improved by more than 3%. **All 256 have the same eight fixed digits.** Read from tooth 0 on the left, with each dot independently either 0 or 1.

```text
0123456789012345   tooth index, last digit
3......233.3232.   cuts
```

The 256 results span just 172.1991 to 172.2917 pN nm. The minimum is unique on the rounded grid. The differences within this family may be smaller than changes caused by numerical resolution.

Starting from **any** of those 256, substitute a different cut at one position. Of the 48 alternatives, 46 still beat the best repeated tooth. The two exceptions are always cut 2 at tooth 8 or 9. All the alternatives pass the balance constraint. By comparison, 14 of the 48 single changes from the best repeated tooth improve its score. We check specific substitutions in a drawing. No physical damage or failure rate is implied.

For the selected pattern, changing tooth 8 from 3 to 2 moves the signed error from +208.427 to −1,127.151 pN nm at a driver turn of 14.625 pitches under the positive load. Changing tooth 9 instead moves it from +201.372 to −1,023.953 at 15.625 pitches. These are the largest increases in squared error in the two interventions. Other angles partly offset them. Sampling just one or two convenient poses could miss the effect entirely.

### How to check the count

Split the ring in two. Each half has 65,536 assignments. Sum the terms entirely within one half and sort these losses in groups by the codes on its boundary. Every remaining term involves only boundary codes from the two halves. For fixed boundaries, add this crossing cost to a left loss, then count sorted right losses below the remaining error allowance. All comparisons use integer squared errors. Remove the independently enumerated balance exclusions and count the shorter repeats separately.

The [counter](../src/atompile/tooth_counts.py) and [script](../scripts/workshop/tooth_counts.py) recovered the same [counts](../reports/tooth-counts.json) with the split through teeth 0 and 8 and with the split advanced five positions. All 20 named assignments agreed with the original scores. The [tests](../tests/test_tooth_counts.py) check the counting algorithm against small exhaustive examples and directly evaluate all 256 assignments in the family above. Their exact count rules out other assignments above that improvement threshold. The 12,288 individual substitutions are checks on related designs and include duplicates.

```sh
python scripts/workshop/tooth_counts.py --verify
```

The counts use no data from finer angular grids, motion or flexible contact. They concern designs at one specified mounting and the same two signed loads used to select the pattern.

## What changes when a cut changes?

Changing two carbon sites and their caps can change the forces on the driver. It can also rotate the entire follower to a new equilibrium. To separate these effects we can measure one gear at the other's position.

This [diagnostic](../src/nanollm/workshop/tooth_change.py) deliberately starts where earlier results were extreme. For each of the two sensitive substitutions above and each load sign, take the largest increase in squared error on the original grid. That fixes four windows around indices 234, 214, 250 and 231 respectively. In each window, check the center and four positions on each side at intervals of 1/128 driver pitch. Rebuild all four tooth variants, holding the other fifteen cuts fixed. These 144 profiles give a local explanation. They are not an independent evaluation of the selected pattern.

At each of these angles, evaluate the full drawing at 5,601 candidate lags. Examine the connected range containing zero. Search for sign changes in net torque, check which ones restore the follower and refine each bracket separately. Compare the seated poses selected at 1,401, 2,801 and 5,601 lags. Retain all brackets and failed seats. Very narrow wells could still fall between sampled positions.

Call cut 3 the original and cut 2 the replacement. Let A and B be their respective seated output angles. Evaluate both gears at both A and B while keeping the driver fixed.

1. Replace the cut at A. Then move the replacement to B.
2. Move the original to B first. Then replace the cut there.

Both paths must give the same total change in input reaction. The [analysis](../src/atompile/tooth_change.py) averages the two fixed-angle changes to estimate the local contribution. Average the two moves in angle to obtain the contribution of reseating. The difference between the local changes reports how much the answer depends on the order of these operations. Also sum the torque from each isolated group of twelve atoms. At a fixed pose its change must explain the entire difference. A fixed pose off equilibrium is a diagnostic calculation, with no assumption that the tooth could operate there.

```sh
python scripts/workshop/tooth_change.py --check
```

The check uses only the stored data. To measure again in a new location, pass fresh paths to `--out` and `--readings` with `--record`, then replay with `--verify`. Finite differences of bare contact energy check both holding torques, including those away from equilibrium.

### The rest of the rim can dominate the change

At 14.625 driver pitches under +925 pN nm, replacing cut 3 at tooth 8 by cut 2 changes the required input torque from +670.94 to −664.51 pN nm. The follower moves only −0.02825 tooth pitches. Both cuts have a single resolved stable seat here. No switch between two coexisting stable wells is required to see the large difference.

The following calculation uses only the two seated endpoints. For each cut, sum the input moment of contact with its twelve tip sites. Subtract that sum from the full reaction to find the contribution from the rest of the drawing. The entries show the replacement minus the original. Units are pN nm.

| Tooth | Turn in pitches | Output load | Twelve sites | All other sites | Total change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 14.625 | +925 | −177.76 | −1,157.69 | −1,335.45 |
| 8 | 13.375 | −925 | +1,110.50 | +189.52 | +1,300.02 |
| 9 | 15.625 | +925 | −111.16 | −1,114.07 | −1,225.24 |
| 9 | 14.4375 | −925 | +855.18 | −38.40 | +816.78 |

At both positive peaks the unchanged sites account for most of the shift. Their geometry changes only through the rotation of the follower. At both negative peaks the twelve sites contribute more. The tip column also includes the change in pose. It does not isolate the effect of shape alone.

The fixed-angle experiment shows why a single attribution percentage would be misleading. At the first positive peak, changing cut while holding A gives −6,379.88 pN nm. Holding B gives −178.69. Across the four windows, 18 of the 72 off-equilibrium evaluations of cuts 2 and 3 at each other's angles violate the gap or support limit. The averages over both paths in the [report](../reports/tooth-change.json) are algebraic diagnostics only.

All 144 original seated evaluations passed. Of those, 138 profiles showed one resolved stable crossing and six showed two. Doubling the intervals from 2,801 to 5,601 samples changed no selected lag by more than 10⁻⁷ pitch. The largest discrepancy between energy derivatives and either measured moment was 0.000273 pN nm or less. Two Spark runs gave identical [readings](../reports/tooth-change.json.gz). The [checks](../tests/test_change_analysis.py) reconstruct the table above from those readings. These stationary poses tell us nothing by themselves about how a moving follower gets from one to the next.

## What happened between the sampled angles?

**The irregular winner lost its advantage on both finer grids.** All 21 complete drawings had acceptable equilibria at every requested load and angle. On the original grid all 10,240 comparisons of the full drawings with the local table matched to the last integer tick. This count excludes the separate mask 963 control. Two Spark runs gave identical [measurements](../reports/tooth-scan.json.gz) and [summaries](../reports/tooth-scan.json).

Compare the root mean square error of input torque from half the signed output torque, in pN nm. Each row compares the same two drawings. The first grid uses linear interpolation. The others use 32 torque bisections after a finer lag scan. A positive change means the irregular design performed worse.

| Angles per pitch | Repeated cut 0 | Indexed pattern | Change |
| ---: | ---: | ---: | ---: |
| 16, original | 177.685 | 172.199 | −3.09% |
| 16, original angles with bisection | 177.685 | 172.198 | −3.09% |
| 32 | 171.209 | 180.071 | +5.18% |
| 64 | 173.113 | 182.186 | +5.24% |

The lag calculation explains less than 0.001 percentage point of the change at the original angles. **The locations of the angles matter.** Divide the 64-angle data into four interleaved sets of 16. Each set spans the same 16 driver pitches with both load directions. Only the first set was used for the original optimization.

| Offset in intervals of the original grid | Repeated cut 0 | Indexed pattern | Change |
| ---: | ---: | ---: | ---: |
| 0 | 177.685 | 172.198 | −3.09% |
| ¼ | 178.363 | 186.155 | +4.37% |
| ½ | 164.478 | 187.614 | +14.07% |
| ¾ | 171.563 | 182.381 | +6.31% |

At 13.59375 driver pitches and +925 pN nm the uniform drawing missed the ideal input reaction by +76.067 pN nm. The indexed drawing missed it by −929.510 pN nm. This angle sits exactly halfway between two original samples. All ten largest increases in squared error occurred off the original grid. Together they account for 78.04% of the **net** increase, including improvements elsewhere in the denominator. The [checks](../tests/test_tooth_refinement.py) reconstruct the comparison. The dense-grid change was +7.47% on positive loads and +3.08% on negative loads.

This is a failure of the selected pattern to generalize across angles. Its optimality for the original finite grid still holds. The phase-shifted test in [Whole Pattern](whole-pattern.md) and the [flexible pair](loaded-mesh.md) keep their earlier rules. The latter uses only the original input angles. Any success at those particular angles must be interpreted with this sensitivity in mind.

## Did the irregular teeth help the gears turn?

**Only with the speed controller.** At a nominal load of 925 pN nm, the indexed pattern passed 103 of 128 starts at both integration steps. Repeating cut 0 passed 111. They shared 101 good starts. The indexed pattern rescued two launches and lost ten. All ten losses occurred under steady torque.

| Drive | Repeated cut 0 | Indexed pattern | Gained | Lost | Both passed | Change in torque, pN nm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prescribed speed | 63 / 64 | 64 / 64 | 1 | 0 | 63 | +0.248 |
| Steady torque | 48 / 64 | 39 / 64 | 1 | 10 | 38 | −7.023 |
| Combined | 111 / 128 | 103 / 128 | 2 | 10 | 101 | −2.488 |

Torque compares the common passes. Use each start’s lower delivered torque across the two steps, then average the paired differences. For a prescribed speed, the controller can supply the torque needed to maintain the specified motion. With constant input torque the machine can slow down, reducing the load at the viscous brake.

At the 1.25 fs step, **every lost start ran too slowly in the second half**. Average output speed on those starts ranged from 81.52% to 89.98% of the target. The minimum allowed is 90%. Eight losses had no other failing check. One also missed the clearance requirement, and one missed both clearance and support force. Four of these ten passed with the coarser step alone. The [launch check](../tests/test_mixed_launches.py) reconstructs each case from the [raw trajectories’ summary records](../reports/tooth-motion.json.gz).

### Other ways to arrange the teeth

These counts are descriptive. The [primary comparison](../reports/mixed-results.json) used the best stationary assignments at periods 1 and 16, fixed before any launches.

| Pattern | Speed passes | Torque passes | Total |
| --- | ---: | ---: | ---: |
| `0000000000000000` | 63 | 48 | 111 |
| `1111111111111111` | 62 | 49 | 111 |
| `2222222222222222` | 64 | 47 | 111 |
| `3333333333333333` | 63 | 42 | 105 |
| `0010001000100010` | 64 | 48 | 112 |
| `3313100033131000` | 63 | 48 | 111 |
| `3010100233132320` | 64 | 39 | 103 |
| `0101002331323203` | 63 | 33 | 96 |
| `0232313320010103` | 63 | 41 | 104 |
| Original profile 963 | 63 | 49 | 112 |

All ten drawings completed every integration. None passed every required start, so none earned a guaranteed torque for the combined service. Both passes over [2,560 launches](../reports/tooth-motion.json) on the Spark agreed, including 866,880,000 integration steps per pass. This is one rigid installation with a fixed drive and brake. It illustrates why a stationary torque score alone cannot select a reliable moving gear.
