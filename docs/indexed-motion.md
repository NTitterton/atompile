# Can we choose the teeth for a moving gear?

The irregular pattern chosen to smooth torque at fixed angles [lost ten good starts under steady input torque](mixed-teeth.md#did-the-irregular-teeth-help-the-gears-turn). On the finer step, the output ran too slowly in the second half of all ten. To see this failure during design, let **both shafts accelerate**.

Keep the [same problem](../configs/indexed-motion.json). Choose one of four cuts on each of sixteen follower teeth. Pass as many of the 128 starts as possible. Keep the same mass, mounting and 925 pN nm brake setting for each. A passing start must meet the original motion criteria with both 5 fs and 1.25 fs maximum steps. Report the 64 speed-controlled starts and 64 torque-controlled starts separately. Compare to sixteen repeats of cut zero, the earlier uniform winner at fixed angles.

The original simulations provide nine indexed drawings for development, including four uniform gears. The previous profile 963 lies outside these choices. Any estimates calibrated on these nine drawings need a test on new designs. We will lock the search procedure and the number of test designs after checking the estimates. Final design scores require direct contact integration.

## Store a force field for each cut

Let `q` count the input shaft’s advance in tooth pitches. With `a` and `b` the angular pitches of the input and output shafts, the input angle advances by `a q` and the output by `b (e − q)`. Here `e` is the instantaneous tracking error in teeth. One period spans sixteen input pitches. Neither the two shaft speeds nor their ratio has to stay fixed.

The [field calculation](../src/nanollm/workshop/indexed_fields.py) samples 256 values of `q` per pitch and 701 values of `e` from −0.35 to +0.35 at intervals of 0.001 tooth. For each pose, compute the contact due to the shared follower atoms. Keep the contribution from each variable tooth separately at the poses where an alternative interacts. Sum energies, forces and torques in tooth order. Use the minimum for contact distance and distance divided by the pair’s interaction diameter. The driver sees the same relative positions as it would in the full assembly at these grid points.

Repeat all measurements with the angle and lag loops reversed. Rebuild one complete gear in each block of 64 input angles, cycling through the nine development patterns. Compare all eight channels at 701 lags at one input angle per block. Require each absolute error divided by one plus the absolute reference value to stay below 10⁻⁸. This tests the split at the nodes. A second check will need to cover **interpolation and movement between nodes**.

The Spark reproduced all 64 blocks in reverse traversal. Across 2,871,296 poses the [field inventory](../reports/indexed-fields.json) records 6,413,690 variable tooth contributions and 1,902,656,440 bytes of node arrays. On 44,864 direct comparisons with rebuilt gears the largest scaled discrepancy was 1.3510e-11. This is a check at the nodes. It makes no claim about a moving trajectory.

## Rebuild the fields

Install the [project dependencies and contact kernels](../AGENTS.md#checks). Use a new directory for `FIELD` with at least 4.8 GB of headroom above the disk reserve. Committing the field hashes separately keeps the large numerical arrays out of Git.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
script=scripts/workshop/indexed_fields.py
for mode in measure repeat verify
do
    python "$script" "$mode" --root "$FIELD" --workers 4
done
```

Use `record` before `verify` to create a new receipt in a checkout without one. A repeat verifies the node arrays directly against the first pass. It never substitutes original readings for a missing repeat.

## Let the input shaft accelerate

The [screening integrator](../src/nanollm/workshop/indexed_motion.c) interpolates **one potential energy** and calculates both torques from that energy. At each node, `∂U/∂q = b τout − a τin` and `∂U/∂e = −b τout`. Scale both slopes into grid units, estimate the mixed derivative by averaging the two finite differences and interpolate with a bicubic Hermite polynomial. Join the final input pitch to the first. Recover the transverse force from the balance of both torques over the shaft spacing. Interpolate the other two force components and minimum normalized separation bilinearly.

The gear starts from an engagement computed with the prescribed load for a moving start or zero load for a cold start. Use the original symmetric split of acceleration, rotation and viscous drag. With a speed controller, follow the prescribed input motion, including the ramp from rest. With constant input torque the driver starts from rest or at nominal speed and thereafter accelerates in response to the contacts. Stop an estimate outside the sampled ±0.35 tooth or at a normalized contact distance below 0.62. The scoring limit on tracking error is 0.30 tooth.

To test the implementation we replaced the contact energy with `50 e²` in eV. The two shafts should turn uniformly when started at the nominal speeds with the gear already carrying its load. The [tests](../tests/test_indexed_motion.py) require the average delivered torque to agree with 925 pN nm within 0.004 pN nm on both motors in either direction. They also compare the torques to numerical derivatives of a periodic potential across the seam and reverse the launch order. These tests describe the equations and their implementation. The response of the real drawings is a separate check.

## Check the estimator on real starts

The [calibration run](../scripts/workshop/indexed_motion.py) covers 1,152 starting conditions from nine drawings. A start that passes one of the direct evaluations and fails the other counts as a failure. The reference counts are 569 of 576 with speed control and 395 of 576 with torque control. On the best repeated cut from the stationary search, the torque motor succeeded on 12 of 16 cold starts going forward but only 5 of 16 in reverse. A rule that accepts every case would score 83.7% overall. It would miss every failure.

| Setting | Samples per input pitch | Lag interval, teeth | Maximum step, fs |
| --- | ---: | ---: | ---: |
| Coarse | 64 | 0.005 | 40 |
| Medium | 128 | 0.002 | 20 |
| Fine | 256 | 0.001 | 10 |
| Short step | 256 | 0.001 | 5 |

Record the false passes and false rejections on each motor and gear. Check the numerical errors against both reference step sizes on the launches the estimate completes. The [scorer](../src/atompile/indexed_motion.py) checks the speed ratio, average and late output speed under torque control, tracking error, contact distance, support load, energy supply and work balance. A stop or missing initial seat cannot qualify. Repeat the calculation in reverse order and require identical estimates.

Use the settings above and the [same single-thread environment](#rebuild-the-fields) with a C compiler. Set `HASH` to the SHA-256 of `reports/indexed-fields.json`. Run `record` first for a fresh destination. The last command reads the compressed estimates and uses the original launch measurements to check the scores without the large fields.

```sh
script=scripts/workshop/indexed_motion.py
python "$script" verify --fields "$HASH" --root "$FIELD" --workers 2
python "$script" check --fields "$HASH"
```

## What can we reuse in a search?

For each sampled pose save the common contact terms and the alternatives at each active tooth. To reduce resolution drop patches whose original angle or lag would be skipped, keeping the order of the remaining additions. All 16 choices still contribute to the gear’s **moment of inertia** even if only one tooth is currently touching.

The [candidate code](../src/nanollm/workshop/indexed_candidates.py) starts from a complete body with the first choice at every position. For a changed tooth, add the change in its first moment divided by the finished mass to the transverse center shift. Add the change in its sum of mass times radius squared to the polar moment. Balance uses the full shift, including the previous body edit. This avoids rebuilding thousands of identical atomic neighborhoods. The shortlist needs an independent check against complete assemblies and another score with the full inertia. A small difference in the last digit of the inertia can change a trajectory.

## Did the screen catch a bad start?

At the shortest step it caught **173 of the 188 failures** across both motors and rejected three passing starts. All four estimates classified every one of the 576 speed-controlled starts correctly, including the seven failures. All the errors came under steady input torque.

There are 395 paired passes and 181 failures on the torque motor. Compare its 576 estimates to those outcomes. The last two columns give mean absolute errors relative to the 1.25 fs full-contact reference. Late speed is the average over the second half as a percentage of nominal speed. Torque is effective mean output torque in pN nm.

| Setting | Predicted passes | False passes | False rejections | Late speed error, points | Torque error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coarse | 407 | 37 | 25 | 1.739 | 9.106 |
| Medium | 409 | 27 | 13 | 1.289 | 6.138 |
| Fine | 408 | 25 | 12 | 0.915 | 4.316 |
| Short step | 407 | 15 | 3 | 0.764 | 3.642 |

The [paired estimates](../reports/indexed-motion-pilot.json.gz) repeated exactly when we reversed both the case order and the launch order. All 4,608 estimates completed. Of the 18 mistakes at 5 fs, fourteen came in reverse, split evenly between starting from rest and starting in motion. On the repeated cut 0 the estimated and direct counts both came to 111, but matching totals alone cannot establish agreement on every start. Across the nine earlier gears this setting overestimated the pass count by zero to four starts.

The two finest settings use the same spatial field. Dropping the maximum step from 10 fs to 5 fs roughly halved the number of disagreement cases. The [full comparison](../reports/indexed-motion-pilot.json) retains every gear separately. This pilot gives us a reason to screen new tooth patterns in motion. Its results also suggest that an apparent gain of a few starts may disappear under the original two-step test.

## Match both step limits

We tried one more setting after examining the pilot. Keep the full 256 × 701 spatial samples per pitch. Integrate again at the reference maximum step of **1.25 fs**. Now require each start to pass both the 5 and 1.25 fs estimates, just as on the direct test.

| Estimate | False passes | False rejections | Matched passes | Matched failures |
| --- | ---: | ---: | ---: | ---: |
| 5 fs | 15 | 3 | 961 | 173 |
| 1.25 fs | 15 | 2 | 962 | 173 |
| Both | 11 | 5 | 959 | 177 |

On the nine known gears, using both steps overestimated the count on each gear by zero to two successes. The [refinement report](../reports/indexed-refinement.json) also compares each timestep with its corresponding direct calculation. The reversed run reproduces all [1,152 finer predictions](../reports/indexed-refinement.json.gz). To verify, run `python scripts/workshop/indexed_refinement.py verify --root "$FIELD"`. Use `check` for a replay from the saved data.

## Choose for motion first

Use the [locked budget](../configs/motion-search.json) to compare **one designated primary proposal** with sixteen copies of cut 0 on the original mounting. A win means strictly more than 111 of 128 paired starts under **direct** integration. Retain measured torque and the newly lost and gained starts. Count the failures from rest in reverse separately. We already know the previous nine results and used them to develop the estimates. A win on this installation alone would call for tests on new installations.

The search fixes the driver, gear body, material, mass, spacing and register. Only the sixteen tooth choices can evolve. The [population code](../src/atompile/motion_search.py) does the following.

1. Start with 512 candidates including all 256 four-tooth patterns repeated around the follower, all single edits to a uniform drawing, the nine development designs and [two stationary challengers](reversible-teeth.md#give-the-challengers-new-positions). Fill unused slots with random eligible drawings. Each tooth has four alternatives.
2. For each of 24 generations, keep the older candidates. Propose 256 new ones. Draw from the first 48 or 256 parents, optionally take a contiguous arc from a second parent and change one to six teeth. Reject duplicates and all 17,619 center-shift exclusions. Evaluate **every** start. Rotate selection among the overall pass count, the weakest of eight starting conditions, reverse starts from rest under torque and the number of passes with a margin.
3. Filter 6,656 → 768 → 192 → 48 with progressively finer estimates. Always retain the eleven known controls and reserve 64, 24 and 8 more places for patterns with period at most four. Estimate 40 fs, 20 fs, 5 fs and 1.25 fs in that order with the spatial grids from the pilot. Every gear in the last two stages gets the inertia of the complete drawing. There are **980,992 start estimates** in one pass. Require an exact repeat with reversed processing order.

When there are two or more stages, rank the starts that pass **both of the last two**. A passing start with a margin clears the extra requirements of normalized separation at least 0.685, support at most 7.8 nN and late speed at 91–109% of target for the torque motor. Break overall ties by the sum of both pass counts, passes with a margin, passes at all resolutions so far, paired torque passes, cold reverse torque passes and then smaller drawing code. The [selection record](../src/nanollm/workshop/motion_search.py) stores a bit per start in every candidate’s pass and margin masks. Count bits from zero, starting at the least significant bit. Number them `8j + 4t + 2c + r` for opening `j` and flags for torque drive, cold start and reverse.

Withhold all eleven controls when picking four new challengers. First select the overall winner. Next select the best remaining short pattern, then the best remaining cold reverse design and finally the remaining winner on passes with a margin. Include the two stationary challengers for a total of six **new** direct evaluations. The first selection is the primary comparison even if one of the other five eventually does better. This procedure uses the simulator and a population search. No language model sees the measured outcomes or chooses among the results.

```sh
script=scripts/workshop/motion_search.py
for phase in measure repeat verify check
do
    python "$script" "$phase" --fields "$FIELD" --home "$SEARCH" --workers 3
done
```

Use a new directory in `SEARCH` separate from `FIELD`. For a fresh run replace `verify` with `record`. To check only the population, selection and drawing reconstruction from the saved masks, use `python scripts/workshop/motion_search.py check`.

## Test the six drawings in motion

Commit the [selection](../src/nanollm/workshop/motion_search.py) and the search history before the [direct trials](../src/nanollm/workshop/motion_trials.py). Retrieve the SHA-256 of `reports/motion-proposals.json` from the committed version. Pass it as `PROPOSALS` below. All six selected drawings use identical mounting and loads to the [ten earlier direct tests](mixed-teeth.md). There are 16 openings × two motors × two directions × two initial speeds. An opening passes a start only when it meets the original requirements at **both** 5 fs and 1.25 fs. This gives 128 decisions per design after checking 256 launches.

The primary comparison is the change from **111 of 128** for the repeated tooth to the score for the first new proposal. An improvement requires at least 112. Count the openings gained and lost even in a tie. For the same successful starts on both designs, also compare mean torque. The two motors, four starts per motor, five other proposals and the reliability of each prediction method are secondary comparisons. A gain on this grid alone cannot guarantee performance across all starts or establish the behavior of flexible gears.

```sh
script=scripts/workshop/motion_trials.py
for phase in measure repeat verify check
do
    python "$script" "$phase" --proposals "$PROPOSALS" --root "$TRIALS" --workers 2
done
```

Use a fresh directory in `TRIALS`. The repeat reverses group order and re-integrates every case. To split the work, set `--start` and `--end` to disjoint half-open ranges within 0–192 for the first two phases only. Each group consists of one timestep, one opening, one drawing and eight starts. Run `record` in place of `verify` with fresh output paths. The final `check` can also run from the reports alone.

## What did the search predict?

The [search history](../reports/motion-search.json.gz) covers 6,656 patterns and 980,992 estimated starts, repeated in the other order on the Spark. Each displayed digit gives the local cut on one of the 16 teeth. The [six direct-test choices](../reports/motion-proposals.json) include four search results and two new controls.

| Selection | Tooth pattern | Estimated passes on both fine steps | Of those, with steady torque | Passed across all four estimates |
| --- | --- | ---: | ---: | ---: |
| Primary | `2121011122020131` | 119 | 55 | 116 |
| Period four | `0110011001100110` | 113 | 50 | 111 |
| Reverse starts from rest | `1333331022111133` | 110 | 46 | 109 |
| Extra margin | `3311010333011133` | 116 | 53 | 116 |
| Equal, control | `0011100033101000` | 113 | 49 | 112 |
| Mixed, control | `0000000000100000` | 111 | 47 | 109 |

The primary candidate has a predicted advantage of eight starts over repeating cut 0, all in the same 128-start panel. The two **estimated** fine steps are 5 and 1.25 fs. A separate direct calculation at these steps determines whether the improvement survives. Only the first pattern can win the registered comparison.

### Which version produced the launch records?

The first runs use the [measurement driver](https://github.com/NTitterton/atompile/blob/704a2212758c9f9252d39a36e40155d6963d1c35/src/nanollm/workshop/motion_trials.py) with SHA-256 `8d571a8c28927183c4ddda38baf9b50278873746dbc7985c0e5c8291169dcc95`. We found a reporting mistake while the finer launches were running. The original code tried to combine two fields named `reference`, which would raise an exception when assembling the summary. The integration, admission criteria, predictions and scoring functions are unchanged.

The [updated writer](../src/nanollm/workshop/motion_trials.py) keeps the control report digest in `reference` and the sixteen-digit control in `reference_pattern`. `driver` identifies the acquisition code and `reporting` identifies the code that wrote the summary. Every raw group, including its repeat, must agree on the exact acquisition driver.

For a fresh run use one version through both passes and `record` into an empty output location. To match the collection identity of the initial measurements, use the linked version for `measure` and `repeat`, then the updated writer for `record`, `verify` and `check`. The verifier accepts only the known initial driver or the current driver. It still compares every other source, configuration and measurement without an exception.

## Did the irregular teeth help?

**Yes, on this particular mounting.** The [direct tests](../reports/motion-trials.json) gave the primary pattern `2121011122020131` **118 successes in 128 starts**. The uniform reference had 111. Both use the same body and mass at the same 925 pN nm brake setting. Each success required passing at **both** timesteps. The Spark reproduced all [1,536 new launches](../reports/motion-trials.json.gz) in reverse group order. One pass took 520,128,000 integration steps.

| Selection | Passed | New passes | New losses | Reverse from rest under torque, of 16 | Change in matched torque, pN nm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeating cut 0 | 111 | — | — | 5 | — |
| Primary | **118** | 11 | 4 | 11 | −3.353 |
| Period four | 111 | 3 | 3 | 6 | −0.656 |
| Reverse starts from rest | 111 | 12 | 12 | 14 | −2.222 |
| Extra margin | 116 | 8 | 3 | 7 | +0.429 |
| Equal, control | 112 | 4 | 3 | 4 | +0.407 |
| Mixed, control | 111 | 2 | 2 | 5 | +0.154 |

The primary design started in reverse from rest under torque at six more openings without giving up any of the five that already worked. All four newly lost starts were forward under torque, three from rest. The reverse specialist reached 14 of 16 in its target condition, but lost as many launches elsewhere as it gained.

For each successful start take the lower mean delivered torque across the two timesteps. Compare only starts that passed with both drawings. The primary pattern scored 883.403 versus 886.756 pN nm on the 107 matched starts, a loss of 0.38%. The extra-margin pattern offers a different tradeoff on its 108 matches. Each row has its own matched set. The 128 starts share one installation. A repeat checks computation and adds no new installation.

The screening estimate missed one failure for the primary pattern. Across the six patterns there were four false passes and one false rejection in 768 predictions. These are selected candidates. The remaining thousands of configurations have no comparable direct score. The [crossed-body experiment](crossed-gears.md) tests whether the gain survives a different interior and brake. Neither rigid-body test measures fatigue or experimental reliability.
