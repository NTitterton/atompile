# Designing the two rotors together

The main benchmark tests placement within given geometries. The [tooth study](motion.md#reshaping-teeth) tests an optimizer that learns a single distribution over a specific assembly. This follow-up gives the chosen language model direct control of both surfaces and their relative pose. Keep all three results separate.

[Training](#training-and-evaluation) · [Complete cycles](#complete-cycles-on-reserved-requests) · [Six example designs](#six-designs-for-one-request) · [Run your own design](#worked-manual-example) · [Play a match](#play-a-match) · [Improve a mount](#optimizing-a-new-brief)

## What can change

Use the library S8 and S16 spur gears and the [same edit rules](../src/nanollm/gears/carve.py) as the tooth study. Each physical edit removes a repeated carbon row or set of rows from every tooth of one rotor, removes attached hydrogen atoms and caps newly exposed bonds. The same graph and steric tests give 44 choices on each part. Each choice is an exact modification of a known atomic structure. No new atoms of other elements, independent atom diffusion, pins or housing are modeled.

Each request specifies the two rotors in order, a window of allowed mount positions, pitch time, signed load, support force limit and one of three objectives. Include one measurement of the unchanged pair at the center of the window under nominal operation. Every method gets the same information and the same permitted edits.

The model scores the following disjoint groups of tokens with one forward pass. For each group, normalize over legal tokens only. Read one token from each group, preserving leading zeros. The product of the five probabilities is the probability of the complete assembly, conditional on the request. This factorization can combine individually promising decisions that work poorly together. Always evaluate the whole assembly in the simulator.

| Codes | Choice |
| --- | --- |
| 000 to 060 | Valid edit of the driver. 000 keeps it intact. |
| 100 to 160 | Valid edit of the follower. 100 keeps it intact. |
| 200 to 208 | Add −1 to +1 Å to the center distance, in steps of 0.25 Å. |
| 300 to 306 | Add −3 to +3 Å to the axial offset, in steps of 1 Å. |
| 400 to 415 | Select the starting tooth of the follower. Stop at 407 on an eight-tooth follower. |

Some numbers in each edit group are invalid. Consult the generated catalog. A request has 975,744 or 1,951,488 legal assemblies depending on the follower. The largest language model sees the text of the problem. The geometry generator receives typed indices only.

## Experiment fixed before training

Use the [assembly configuration](../configs/synthesis.json). The original placement adapter is selected by the main validation score. Start a separate copy of that adapter with the same rank and the same four adapted layers on the matched model. Never use the primary test scores to choose the starting weights. Retain both adapters independently.

Use S8–S8, S8–S16 and S16–S16 for learning. All belong to the original training partition. Draw different operating windows for supervision and live matches. Validation and test reserve separate sets of absolute loads and pitch times. Reverse the unequal pair to S16–S8 as a transfer check only at final evaluation. The parts are familiar. Their order, speed ratio and inertia in this combination are new.

| Stage | Load magnitudes in pN nm | Times in ps per pitch | Requests per pair |
| --- | --- | --- | ---: |
| Nominal supervision | 360, 810, 1350 | 18, 36, 54 | 384 windows × 6 goals and support combinations |
| Live league | 360, 810, 1350 | 18, 36, 54 | 256 |
| Validation | 620, 1020 | 24, 42 | 24 |
| Full-cycle test | 480, 1170 | 30, 48 | 24 |

Both signs of rotation are allowed. Use a fixed seed. Every window is sampled without replacement within its partition. Sample the objectives in balanced blocks. The supplementary test checks new operating conditions on this small family, not performance on arbitrary machines.

### Supervision

Each training window receives 32 complete proposals. Include the uncut center, unchanged parts at other locations, single-part edits and two-part edits. Evaluate each for two pitches with a 0.02 ps step. Rerank those physical trajectories for each of six objective and support combinations. Keep failures and ties. Retain all competitors, atom edits and outcomes. This yields 36,864 simulated trials and 6,912 labeled requests. The teacher is the best of this set. It has no access to the rest of the design space.

### Self-play

Run four epochs of new physical matches. On every request draw four candidate programs from the current policy. Independently choose either a current or uniformly sampled historical rival and draw four opposing programs. Each pair shares the same three conditions. Re-evaluate on new operating errors each epoch. Score nominal operation, a mount perturbation, and a second perturbation with 40% extra load, a 25% shorter pitch time and a small change to interaction lengths. Initial start indices for stress trials are even during training. Score each program with the [moving-gear thresholds](motion.md). Weight nominal utility by 25%, the three-condition mean by 25% and the minimum by 50%.

Use the signed margin contest payoff, a leave-one-out baseline over the four contests, KL to the selected supervised distribution, entropy and an allowed-code loss. This schedule uses 12,288 duels, 24,576 proposed assemblies and 73,728 condition evaluations before any exact duplicate reuse. Save the actual proposed programs, conditions and outcomes separately from the training summaries. An aborted engagement is a measured failure.

### Selection and full turns

Rank epochs by mean greedy robust utility on the 72 validation requests, using four pitches per condition. Include the initial policy for each stage. Keep the best supervised epoch and report the best updated self-play epoch even when it falls short. Lock the higher-scoring checkpoint before opening the 96-request test.

For every final request, simulate one complete cycle of teeth on each gear, eight or sixteen pitches, with a step of at most 0.01 ps. Use the three preceding condition types plus a cold reversal. Use odd starting indices for all three stress trials. Compare the unchanged central pair, a seeded uniform program, the initial language policy, the supervised policy and the policy after self-play. Re-run both learned proposals with their exact mount but with both edits removed. This last comparison isolates the effect of reshaping the teeth on the proposed mount.

Report robust utility, completion, admissibility, useful work relative to positive input work and any drawdown of stored energy, delivered fraction with failures assigned zero credit, and material use. Compare programs on identical requests and show the reversed pair separately. Even an admissible cold reversal remains a result of a rigid, zero-temperature interaction model.

## Building the nominal trials

```sh
sh scripts/build-contacts.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/assembly_trials.py --workers 3 --pairs S8-S8 S8-S16
python scripts/assembly_trials.py --workers 3 --pairs S16-S16
```

Each run can resume without repeating completed windows. The files in `runs/synthesis/teachers` retain the seed recipe, simulator and source digests. Use a fresh destination for protocol changes.

## Training and evaluation

The nominal trajectories, validation and play reference measurements can run independently. Once all training pairs have completed, freeze the three tables. The input text contains the measured center response. The training target lives in a separate column of the observation record. Neither that record nor the staging placeholder is part of the model prompt.

```sh
python scripts/assembly_prompts.py --roles supervision play validation
# Continue from the locked primary model on the GPU host
python scripts/assembly_model.py cache
python scripts/assembly_model.py fit --workers 7
# The last command writes the validation lock
python scripts/assembly_prompts.py --roles test --workers 7
python scripts/assembly_model.py cache-test
python scripts/assembly_model.py test --workers 7
```

The `runs/synthesis/rl/matches` directory retains every pair of competitors, perturbations, motion summaries and errors. Validation is repeated after every epoch. The lock rechecks the validation predictions, source model, every played request and complete epoch coverage. Final simulation blocks are resumable. They cannot be reused for a different list of programs, scenarios, model or simulator build.

The [test report generator](../src/nanollm/synthesis/final.py) uses 4,096 paired bootstrap resamples of whole requests within each ordered gear pair. The 5th and 95th percentiles show sensitivity to which operating problems are sampled. They exclude variation across independently trained models and uncertainty in the force law. Energy ratios exclude unbalanced motions. The separate unconditional score credits zero delivery whenever any admissibility test fails.

## What happened during fitting

The starting model changed teeth on 72 of 72 validation requests. **After every supervised epoch its first choice left both gears intact on all 72.** The supervised model learned where to mount them. At the selected epoch, 100 of the 216 conditions passed, including all three for 24 requests. The fourth epoch of self-play changed teeth six times and passed 92 of the 216 conditions, including all three for 26 requests. Its average robust utility was lower.

| Stage | Initial | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supervision | −0.3260 | −0.2062 | −0.1705 | −0.1457 | −0.1703 | **−0.1289** | −0.1375 |
| Self-play | −0.1289 | −0.1630 | −0.1898 | −0.1746 | −0.1593 | | |

The [validation lock](../reports/assembly-lock.json) selects the supervised checkpoint. This continuation trained 2,904,192 parameters. It made 336 supervised updates on 10,865,412 tokens and 96 league updates on 804,848 tokens. The 12,288 duels required 73,686 distinct condition evaluations within the match batches, totaling 222,843,117 integration steps.

### Complete cycles on reserved requests

The [test report](../reports/assembly.json) covers 96 requests with four conditions each. All seven arms shared those conditions. Reusing exact repeats reduced 2,688 assigned trials to 1,948 integrations and initial seating checks, totaling 64,369,604 steps. The selected model kept both rotors intact on **all 96** requests. Its gains here come from the mount. The league policy edited 20 pairs, yet removing those edits left its overall pass count unchanged.

| First proposal | Edit on requests | Robust utility | Completed | Passed | All four passed | Delivery with failures at zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncut center | 0 | −0.4523 | 212 | 113 | 17 | 22.38% |
| Uniform | 96 | −0.5096 | 199 | 104 | 13 | 20.61% |
| Placement adapter before assembly training | 96 | −0.6434 | 203 | 63 | 6 | 11.27% |
| Supervised, selected | 0 | −0.4043 | 223 | 119 | 23 | 24.01% |
| League | 20 | −0.4242 | 222 | 116 | 21 | 24.13% |
| League mount, both intact | 0 | −0.4250 | 220 | 116 | 21 | 24.13% |

Utility penalizes aborts and worst cases. Supervision improved mean utility over the initial placement adapter by 0.2391, with a paired 90% interval from 0.1774 to 0.2997. Its difference from the uncut center was +0.0480 [−0.0274, +0.1223]. The league change from supervision was −0.0199 [−0.0626, +0.0203]. The corresponding change in credited delivery was +0.12 percentage points [−2.53, +2.75]. The evidence supports a gain over the initial adapter. It does not resolve the difference between the two trained policies.

| Ordered mesh | Uncut center | Uniform | Initial | Supervised | League |
| --- | ---: | ---: | ---: | ---: | ---: |
| S8–S8 | 42 | 26 | 25 | 44 | 36 |
| S8–S16 | 2 | 16 | 1 | 0 | 1 |
| S16–S16 | 69 | 62 | 37 | 75 | 79 |
| S16–S8, reversed | 0 | 0 | 0 | 0 | 0 |

Each row has 96 trials per policy. The 119 supervised passes comprised 33 at the nominal setting, 32 under misalignment, 23 at overload and 31 on cold reversal. Every reversed supervised trial collided. The [single S8–S16 example](#six-designs-for-one-request) uses a different operating request and cannot explain away the failures on this panel.

Among the 223 completed and balanced supervised trials, the load received 9,370.77 eV from 13,815.42 eV of positive motor work and 15.38 eV of stored energy drawdown. That gives 67.75% in aggregate, including trials that failed mechanical limits. The corresponding league fraction was 65.49%. Mean material fell from 15,824 atoms and 137,776 Da to 15,724 atoms and 136,954 Da.

### Does the teacher overrepresent intact gears?

The generator deliberately includes unmodified controls. In the nominal set of 32 assemblies, four slots keep both rotors intact, four keep just the driver intact by construction, four keep just the follower intact, and 20 draw both edits. An unconstrained draw can itself select an intact part. Marginally, a given rotor is unchanged about one quarter of the time while each particular modification appears about once in 59 draws. A policy trained to predict the most successful code can prefer zero even when most winning assemblies involve edits.

We specified this diagnostic after seeing validation and before viewing full-cycle model results. It leaves the selected weights, main test and user-facing default unchanged. On the same 96 requests, leave the mount untouched. For every pair of tooth codes `a,b` divide the product of the model probabilities by

`(4 I[a=0] I[b=0] + 4 I[a=0]/B + 4 I[b=0]/A + 20/(A B)) / 32`

where `A` and `B` are the numbers of legal choices, each including zero. This is the probability under the slot mixture before rejecting duplicates, marginalized over mounts. It approximates the sampling bias because the first slot also fixes the mount and the teacher rejects repeats. Choose the largest ratio with ties in ascending code order. There is no additional search or tuning. Measure both the supervised and self-play policies. For each compare with its original choice and with a seeded uniform draw of tooth codes at the **same** mount.

The primary contrast is the change in mean robust utility for the selected supervised checkpoint. Also count edits, admissible conditions, requests passing all four trials and useful work with failed trials assigned zero. Use 4,096 paired draws within ordered pair. This is a secondary comparison on a shared test set. Keep it separate from the prospectively selected policy and from the fixed-installation transfer exercise.

There are 6,912 supervised winners. Of these, 4,432 edit both rotors, 763 edit just the driver, 967 edit just the follower and 750 preserve both. At the driver position, code zero occurs 1,717 times, against 193 for the most frequent edit. At the follower, the counts are 1,513 and 175. The winning label distribution matters even with a wide choice of legal cuts.

Use the original GPU host and matching cached test prompts to save predictions. Run the last two commands on the same simulator build that produced the main assembly results. They replay the original proposals and require all baseline trajectories to agree exactly.

```sh
python scripts/edit_predictions.py
python scripts/edit_exposure.py --workers 4
python scripts/edit_exposure.py --verify
```

For a [saved prediction](../examples/recordings/assembly.json), you can print both proposals or build the adjusted assembly directly.

```sh
python scripts/edit_choices.py examples/briefs/assembly.json examples/recordings/assembly.json
nanollm synthesize examples/briefs/assembly.json artifacts/examples/learned-prior \
    --recorded examples/recordings/assembly.json --adjust-edit-prior
nanollm challenge artifacts/examples/learned-prior
```

The optional `--adjust-edit-prior` setting works with an adapter or recorded prediction. The [decoder](../src/nanollm/tooth_prior.py) first ranks edit pairs jointly, then combines those scores with the unchanged mount distributions. A budget of one leaves the original mount fixed. For a larger budget, different mount codes can occur across candidates. The selection still uses the short physical test. Each proposal keeps its original model log probability and its separately normalized adjusted log probability. `pair.json` records the rule and the original adapter's digest. The default remains the original policy.

#### Measurements on all 96 requests

The [repeat calculation](../reports/edit-exposure.json) reproduced both unadjusted baselines exactly. We ran 2,192 distinct full cycles and 77,949,336 integration steps. Each row gives the number of requests with any change to the teeth, mean robust utility, passing conditions, requests where all four passed, and delivery with zero credit on failure. Each method gets one proposal per request.

| Checkpoint and rule | Edited / 96 | Utility | Passes / 384 | All four / 96 | Delivery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised | 0 | −0.4043 | 119 | 23 | 24.01% |
| Supervised, adjusted | 96 | −0.3762 | 133 | 22 | 28.13% |
| Supervised mount, uniform edits | 96 | −0.4720 | 108 | 19 | 21.88% |
| Self-play | 20 | −0.4242 | 116 | 21 | 24.13% |
| Self-play, adjusted | 96 | −0.3135 | **148** | 23 | **29.47%** |
| Self-play mount, uniform edits | 96 | −0.4854 | 104 | 17 | 21.21% |

For the selected supervised checkpoint, the primary change in robust utility was +0.0280 [−0.0269, +0.0819]. The interval includes zero. Delivery rose by 4.12 percentage points [+0.76, +7.55]. For the self-play checkpoint the same adjustment increased utility by 0.1107 [+0.0431, +0.1792] and delivery by 5.33 points [+2.14, +8.62]. Brackets give the 5th and 95th percentiles of paired resamples. The adjustment saved about 406 and 404 sites per design respectively.

The policy with the best score in this diagnostic differs from the one selected on validation. We keep the selection and test the apparent change of order separately. The choice of which rule to focus on was informed by these 96 tests.

#### Does the corrected self-play model generalize?

The [repeat protocol](../configs/edit-repeat.json) compares the two original frozen assembly checkpoints on all 128 requests in the [new library test](library.md#fresh-evaluation), at loads and speeds excluded from the earlier experiment. This uses the same operating conditions as the library comparison but leaves all six methods free to select an unrestricted legal program. It does not fit another model. Commit the six predictions per request before opening the complete-cycle results. The new primary contrast is mean admissible delivery with adjustment for self-play minus supervision. Use 8,192 paired resamples of whole requests within ordered pair, signed load and speed. Report the 2.5th to 97.5th percentile interval. Keep reversed order and the effect on shared passes visible.

On the [fresh requests](../reports/edit-repeat.json), correcting the edit frequencies again improved both checkpoints. The primary difference between the two **adjusted** policies was +2.29 percentage points of delivery for self-play [−0.66, +5.27]. This leaves the ordering uncertain. Self-play won on 42 requests and lost on 30, with 56 ties. On their 155 shared passes it delivered 80.53% compared with 81.21% for supervision.

| Checkpoint and rule | Edited / 128 | Utility | Passes / 512 | All four / 128 | Delivery with failures at zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised | 0 | −0.4009 | 157 | 28 | 23.86% |
| Supervised, adjusted | 128 | −0.3399 | 182 | 30 | 28.44% |
| Supervised mount, uniform edits | 128 | −0.5030 | 140 | 18 | 21.32% |
| Self-play | 27 | −0.4009 | 156 | 29 | 23.54% |
| Self-play, adjusted | 128 | **−0.2973** | **197** | **35** | **30.73%** |
| Self-play mount, uniform edits | 128 | −0.5154 | 132 | 18 | 20.21% |

Holding the **self-play weights and mounting** fixed, adjustment improved delivery by 7.19 points [4.35, 10.09] over the original decoder. The load received 82.44% of supplied energy on their 138 common passes, up from 77.80%. The improvement over random cuts at those mounts was 10.51 points [6.58, 14.42] across all cases. The control used the same sampled cuts for both checkpoints.

This result depends on the mesh. Adjusted self-play passed 113 of 128 conditions on S16–S16, 56 on S8–S8 and 28 on S8–S16. It passed **none** on the reversed S16–S8. Adjusted supervision passed three on that reversal. These results support correcting the teacher's sampling bias on the familiar gears. Validation selected the original supervised checkpoint and this follow-up leaves that choice in place.

The repeat also produced a separate research adapter for the self-play checkpoint. Its [portable reader check](../reports/reader-assembly-rl.json) used a 262-token assembly prompt. All five top choices matched PEFT 0.22.0 and the last hidden state agreed exactly. The largest per-field total variation was 0.01123. These checks cover the unadjusted field probabilities before applying the teacher correction.

Follow the [library forecast order](library.md#fit-and-hold-back-complete-cycles) to create and check these predictions before testing. To try the alternative adapter, run the following on the training host in the model environment. The seven primary exports retain the original validation choices.

```sh
variant=artifacts/alternatives/nanollm-assembly-rl
python scripts/check_adapter.py assembly --adapter "$variant" --report artifacts/assembly-rl-check.json
nanollm synthesize examples/briefs/assembly.json artifacts/adjusted-rl \
    --adapter "$variant" --adjust-edit-prior
```

### Six designs for one request

[Play back the motion](../examples/assembly/learned.html) or inspect the adjusted [XYZ coordinates](../examples/assembly/adjusted.xyz) and [bonds](../examples/assembly/adjusted.mol). All designs use the [S8–S16 request](../examples/briefs/assembly.json) at 50 ps per pitch against 900 pN nm. The support limit is 8 nN. The [audit](../reports/assembly-example.json) includes a second integration at half the nominal time step. It agreed on all six nominal pass decisions. Each of the 15 operating conditions counts once, including nominal.

| Policy | Carbon and hydrogen atoms | Nominal peak | Nominal delivery | Passes | Mean delivery with failures at zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| First proposal | 15,824 | 24.51 nN | 64.0% | 0/15 | 0.0% |
| Adjusted first proposal | 15,104 | 4.58 nN | 59.4% | 9/15 | 36.2% |
| Model search | 15,504 | 7.49 nN | 68.0% | 5/15 | 24.2% |
| Uniform search | 15,496 | 6.58 nN | 70.9% | 8/15 | 38.9% |
| Manual edit | 15,584 | 6.99 nN | 46.9% | 8/15 | 26.5% |
| Intact at the manual mount | 15,824 | 28.31 nN | 59.2% | 0/15 | 0.0% |

The [overview figure](../examples/assembly/adjusted.png) uses the unmodified centers from the adjusted XYZ file. The blue driver has 3,080 carbon and 1,326 hydrogen atoms. The orange output has 7,496 carbon and 3,202 hydrogen atoms. Lighter spheres represent the hydrogen sites. The drawing radii of 0.85 and 0.47 Å are display choices. The simulator uses the underlying coordinates and its specified interaction model.

The [renderer](../examples/assembly/preview.cpp) needs a C++17 compiler and zlib. To regenerate this view from the checkout, run

```sh
mkdir -p artifacts/figures
c++ -O3 -std=c++17 -pthread examples/assembly/preview.cpp -lz -o artifacts/figures/preview
artifacts/figures/preview < examples/assembly/adjusted.xyz > artifacts/figures/adjusted.png
```

The model's eight most likely programs all leave the teeth intact. Evaluating those eight for two pitches picked its first proposal again. Changing how we rank tooth edits produced `053 159 200 306 400` at the same mount. The two adaptive searches each spent 131 simulations before the nominal cycle and used seed 347. The model search used the original distribution. Screening costs exclude the shared uncut measurement used to construct the prompt. Uniform search had the highest average delivery fraction with failures at zero. The adjusted design passed one more condition. This is a worked example that informed development, separate from the comparisons on reserved requests.

To regenerate the six designs, use one machine with the [working data](data.md) and the compiled simulator. Keep the output folders together. The last command checks the recording, fingerprints, motions, nominal replays and stress totals.

```sh
set -e
d=artifacts/examples
brief=examples/briefs/assembly.json
record=examples/recordings/assembly.json
nanollm synthesize "$brief" "$d/learned" --recorded "$record"
nanollm synthesize "$brief" "$d/learned-eight" --recorded "$record" --budget 8
nanollm synthesize "$brief" "$d/learned-prior" --recorded "$record" --adjust-edit-prior
nanollm synthesize "$brief" "$d/manual" --program 001 102 204 303 404
nanollm synthesize "$brief" "$d/manual-uncut" --program 000 100 204 303 404
nanollm optimize "$brief" "$d/model-full" --recorded "$record" --seed 347 --full-cycle
nanollm optimize "$brief" "$d/uniform-full" --uniform --seed 347 --full-cycle
nanollm challenge "$d/learned" "$d/learned-prior" "$d/model-full" "$d/uniform-full" "$d/manual" "$d/manual-uncut"
python scripts/assembly_examples.py --root "$d"
```

### Do the demo verdicts survive a smaller time step?

The [offline contest](../examples/drive/README.md#try-your-own-tooth-cuts) runs the same 900 pN nm request with the original ranking, the adjusted ranking and an optional manual program. During the first comparison, the Mac and the Spark gave different work fractions on the adjusted design at 36 ps per tooth. We therefore repeated every one of the 15 conditions for each design at 10, 5 and 2.5 fs. This is a numerical check of a known example.

**All 45 pass or fail verdicts were unchanged across all six runs of each case.** The [Mac measurements](../reports/demo-steps/mac.json) and [Linux measurements](../reports/demo-steps/spark.json) include the 270 individual integrations. The table shows mean work delivery over the 15 conditions with failed runs counted as zero.

| Program | Passes | 10 fs, Mac | 10 fs, Linux | 5 fs, both | 2.5 fs, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, `000 100 200 306 400` | 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| Adjusted, `053 159 200 306 400` | 9 | 36.19% | 36.14% | 36.11% | 35.97% |
| Manual, `001 102 204 303 404` | 8 | 26.50% | 26.50% | 26.50% | 26.50% |

The two builds agree at the displayed precision for the columns marked *both*. At 36 ps per tooth, adjusted delivery varied from 58.82% on the Mac and 58.05% on Linux at 10 fs to 55.52% on each at 2.5 fs. Its peak reaction changed from 7.67 to 5.66 nN, still under the 8 nN limit. With intact teeth and a 1% increase in the interaction length scale, even the 2.5 fs peaks differed sharply, 18.73 versus 30.05 nN. Both failed. Energy balance and a stable verdict leave considerable uncertainty about peak force.

To inspect the two stored panels, run the last command from a checkout. For a new build, first compile the kernels with `sh scripts/build-contacts.sh`. The two trial commands below repeat the motion and recheck the step counts, energy balance and admissibility. The final comparison requires identical programs and starting coordinates on two builds. Replace one of the supplied files by `runs/demo-repeat/trials.json` to compare your results with the other build.

```sh
nanollm demo artifacts/contest --program 001 102 204 303 404 --challenge
python scripts/demo_trials.py artifacts/contest runs/demo-repeat --workers 4
python scripts/demo_trials.py artifacts/contest runs/demo-repeat --verify
python scripts/compare_demo.py reports/demo-steps/mac.json reports/demo-steps/spark.json
```

## From a request to coordinates

The [example request](../examples/briefs/assembly.json) uses 900 pN nm and 50 ps per pitch, outside the labeled duty combinations. One command accepts the five raw tokens for a reproducible manual edit. The other uses the selected adapter. Both run the same motion test.

```sh
python scripts/synthesize.py examples/briefs/assembly.json artifacts/examples/manual --program 001 102 204 303 404
python scripts/synthesize.py examples/briefs/assembly.json artifacts/examples/manual-uncut --program 000 100 204 303 404
python scripts/synthesize.py examples/briefs/assembly.json artifacts/examples/learned --adapter artifacts/snapshots/v1/nanollm-assembly
```

Use the default budget of one for comparisons with the benchmark. For exploration, `--budget 8` takes the eight most probable complete assemblies, screens each for two pitches and runs the highest-scoring one over the full cycle. A user-supplied program must contain all five valid fields. Specify a new output folder each time.

- **pair.xyz** stores the driver first, then the follower, in Å. **pair.mol** is a V3000 connection table containing both rotors. Its edges use the single-bond code for connectivity. No chemical bond orders have been inferred from the CAD. Disable automatic hydrogen addition when viewing it. Some original carbons have three neighbors.
- **geometry.npz** stores the full coordinates, zero-based edges, the driver length and original per-rotor site indices. New cap hydrogens have source index −1. The cap arrays contain the original retained carbon and the deleted neighbor towards which each H was placed.
- **motion.npy** records every time step of a seated pair. Use the column list in **pair.json**. For a given frame rotate the driver about its z axis by the change in its drive angle from the first frame. Rotate the follower around the parallel axis at the requested center distance by the change in its output angle. The angular columns are radians.
- **pair.json** and **design.json** contain the exact placement, program and file hashes. An unseated pair has the requested registration and no trajectory. Every claim about delivery refers to the specified simulated interval.

### Worked manual example

In this [matched pair](../reports/manual-pair.json), the edit removed a recurring flank row from each rotor. At exactly the same registration and mounting, both versions completed 16 pitches in 800 ps at a 0.01 ps step.

| Manual assembly | Atoms | Peak support force | Minimum distance / σ | Delivered fraction | Passed |
| --- | ---: | ---: | ---: | ---: | --- |
| Unchanged | 15,824 | 28.31 nN | 0.656 | 59.19% | No |
| Codes 001 and 102 | 15,584 | 6.99 nN | 0.739 | 46.91% | Yes |

The edit brought the reaction below 8 nN and kept the minimum normalized distance above 0.68. It also lowered the fraction of supplied work reaching the load. This single manually chosen example illustrates a tradeoff. The matched policy comparison uses all of the held-out requests.

To repeat a physical check with the portable folder, build the two native contact libraries and run the following. This uses the stored body coordinates without loading model weights. Keep the original folder with its hashes.

```sh
python scripts/challenge_pair.py artifacts/examples/manual artifacts/examples/manual-uncut
```

The [beam panel](../configs/beam.json) scales the signed load cases with the pair's nominal load. Its 16 trials include a half-step repeat that counts only towards numerical sensitivity. Among the other 15, the manually edited pair completed 13 and passed 8. The intact pair completed 12 and passed none. The edited pair passed all four combinations of ±0.18 Å transverse and ±0.73 Å axial error, the nominal and cold start, the larger contact length and the overload. Both pairs had collisions, with two on the edited pair and three on the original. The manual examples are outside checkpoint selection. Use the independent benchmarks to compare design methods.

### Inspect an exported machine

Open the [manual comparison](../examples/assembly/teeth.html) on disk or make another from the folders above.

```sh
nanollm view artifacts/comparison.html artifacts/examples/manual artifacts/examples/manual-uncut --labels "Manual edit" Intact
```

The viewer checks the exported hashes, coordinates, zero-time pose, load work and trajectory extrema before embedding the data. Supply one folder or compare several that use the same parent parts, load, speed, timestep and requested travel. If present, the panel results appear below the motion. Click an assembly name in the table to switch designs while holding time fixed. An aborted design stops at its last recorded frame.

**Peak force** and **Closest pair** each jump to the selected assembly's own extremum. The two yellow rings mark the atoms with the smallest separation divided by their pair-specific contact length σ at that frame. For the intact machine the peak and minimum coincide at 781.13 ps. Sites 2466 and 14412 are hydrogen atoms separated by 1.738 Å. In the edited machine the largest reaction occurs at 179.41 ps, while minimum separation occurs at 531.82 ps. The support force is the total over the interface. Neither ring assigns causality to an individual pair.

**Overview** restores the whole machine. **Mesh** focuses on the teeth. The wheel zooms, and a drag or arrow keys rotate the view. Tap a sphere for its one-based exported ID. The per-rotor site index shown for retained atoms is also one-based. The data arrays in `geometry.npz` are zero-based.

## Play a match

`nanollm cuts S8` and `nanollm cuts S16` tabulate the valid codes for each role. For the mass, graph size, cap contacts and other checks add `--report cuts.json`. These catalogs require only `nanollm build reference`. Build the native kernels with `sh scripts/build-contacts.sh` before playing.

```sh
nanollm match examples/briefs/assembly.json --left 001 102 204 303 404 --right 000 100 204 303 404 --seed 1900 --rounds 2 --report artifacts/match.json
```

At seed 1900 the edited pair wins both short rounds with mean payoff +0.854. In each round it faces the same three conditions as its opponent. Positive payoff means better relative utility. Either machine can still fail mechanical limits. Add `--full-cycle` for a complete engagement cycle per trial and the finer 0.01 ps timestep.

Use [AssemblyDuel](../src/nanollm/synthesis/environment.py) to try a different policy. The controller receives its own immutable view with the initial prompt, legal menus, previous outcomes and number of rounds remaining. Submit both moves together. Replace either call to `sample` by a function of that player's view.

```python
import json
from pathlib import Path

import numpy as np
from nanollm.synthesis.environment import AssemblyDuel

request = json.loads(Path("examples/briefs/assembly.json").read_bytes())
rng = np.random.default_rng(42)
game = AssemblyDuel(rounds=3)
left, right = game.reset(request, seed=1900)
while not left.done:
    moves = left.sample(rng), right.sample(rng)
    (left, right), (score, other), done = game.step(*moves)
    print(score, left.history[-1].passed, right.history[-1].passed)
record = game.audit()
```

The seed fixes the disturbances. A separate random generator controls the moves. The zero-sum payoff uses the same utility difference as the learned competition. After the final round, `audit()` exposes all programs and trials for replay. Reuse the game with `reset` to keep the catalog in memory.

### Play under steady torque

For an offline game using only the two bundled rotors and a C11 compiler, add `--portable`. Add `--motor` to use both free shaft speeds, the translating support and a cold reverse start. For example, two programs chosen for the same [8 nN request](../examples/briefs/assembly.json) can face a fresh set of placement and load errors.

```sh
nanollm match examples/briefs/assembly.json --portable --motor --full-cycle \
  --seed 1900 --left 057 124 206 300 412 --right 060 159 200 303 400 \
  --report artifacts/motor-match.json
```

The [live RL examples](../examples/drive/README.md#simulate-your-own-assemblies-during-play) expose the same simulator in PettingZoo and Gymnasium and export the resulting atoms and bonds. From a prepared checkout, `AssemblyDuel(powered=True)` runs the torque game directly. For the original Python interface with the isolated build, use `with PortableDuel(powered=True) as game:` from `nanollm.synthesis.portable`.

## Does the learned proposal help at a fixed search budget?

The [guided comparison](../configs/guided.json) separates the value of a learned distribution over the five fields from the value of revising that distribution after observing physical results. This is a deployment study. The original adapter selection and 96-request test remain unchanged. Finish those first.

Use four fixed design briefs. All four request 900 pN nm at 50 ps per pitch, 8 nN support, zero axial displacement and a spacing 2.75 Å above the start of the pair's original spacing grid. Include both orders of S8–S16 and the two equal-sized pairs. Record the five menus at the selected checkpoint and recompute the starting measurement before reusing each prediction.

| Search | Initial probabilities | After a round |
| --- | --- | --- |
| `uniform` | Uniform within each field | Fixed |
| `uniform_adapt` | Uniform within each field | Update from simulation |
| `model` | Tempered model probabilities plus 20% uniform | Fixed |
| `model_adapt` | Same model probabilities | Update from simulation |

For each search, sample eight distinct programs per round for four rounds without repeating an earlier program. Use separate conditional distributions for each of the five menus. For model-guided sampling divide log probabilities by 1.4 before mixing in uniform exploration. The adaptive searches use the cross-entropy method. Keep 50% of the last distribution, 10% of the initial distribution and 40% empirical frequencies among the best four complete programs seen so far. Compare by the same robust utility as in league training. Break ties by ascending program. Use the same stream of random numbers within a round across methods. Rejection of repeated programs can change stream alignment. Methods starting from the same prior see identical first batches.

1. Screen every program on a nominal run, a mounting error and a faster loaded error. Run two pitches with a maximum step of 0.02 ps. This costs 96 evaluations per search.
2. Rerun three finalists over four pitches and five conditions, now including a cold reversal and another mounting error. Use a maximum step of 0.01 ps. These 15 evaluations bring the total to **111 per search**. Reusing exact duplicates between methods saves compute. No extra draws are awarded. Seal the four briefs and three seeds before full-cycle testing.
3. Test each frozen program for a full engagement cycle, at most 0.01 ps per step, with a nominal trial and four examples of each error type including reversal. Starts are even in search and odd at test. Spacing deviates by up to 0.25 Å and the axial offset by up to 0.9 Å. The faster load is 1,260 pN nm at 37.5 ps per pitch with the interaction lengths varied up to 1%. Include the greedy model, intact center and two same-mount controls with cuts removed.

The primary contrast is `model_adapt` minus `uniform_adapt` on full-cycle robust utility averaged over seeds and then over the four tasks. Also report every paired difference, admissibility, completion and delivery with invalid cases given zero credit. The 13 shared cases per brief and repeated seeds do not constitute independent machine families. The unmodified greedy proposal and center are lower-cost references.

```sh
# Use this in place of the one-brief assembly recording
python scripts/record_policy.py assembly --requests examples/briefs/assembly*.json
# On one CPU host with kernels and reference data
python scripts/guided_search.py all --workers 4
python scripts/guided_search.py audit
```

The [solver](../src/nanollm/guided.py) records each request, draw, complete physical response and selection. The audit reconstructs the random draws and validates the time steps, work accounting, admission rules, source files and hashes on the same host. To run a separate comparison use new briefs, a fresh configuration listing their filenames without `.json`, corresponding recordings and a fresh output path.

### What did the feedback buy?

The [paired results](../reports/guided.json) cover 4,005 distinct screening simulations, 675 refinements and 884 complete cycles after sharing duplicate calculations. Each search column below counts one result for each of 4 briefs × 3 seeds × 13 conditions. Delivery includes zeros for failures. Completion alone allows excess support forces and other violations.

| Search | Utility | Finished / 156 | Passed / 156 | Delivery |
| --- | ---: | ---: | ---: | ---: |
| Uniform, fixed | +0.0252 | 112 | 86 | 48.04% |
| Uniform, updated | −0.1329 | 123 | 80 | 46.20% |
| Model, fixed | **+0.0716** | 123 | **93** | **51.15%** |
| Model, updated | −0.0310 | 121 | 76 | 45.13% |
| Same updated model mounts with edits removed | −0.1403 | 113 | 69 | 41.98% |

The primary contrast between the two searches that updated after each round was **+0.1020 utility** for the model. The difference was +0.3642 on S8–S8, +0.0717 on S8–S16, −0.0001 on S16–S16 and −0.0280 on S16–S8. The model won six of the twelve seed comparisons. It passed four fewer tests and gave 1.07 percentage points less delivery. The utility rewards the severity of a failure differently from the pass count.

On this small panel both searches did better when they kept drawing from their original probabilities. On S8–S16 the fixed model passed 29/39 versus 10/39 after updates. All four searches passed every S16–S16 case. None passed one in the opposite order of the unequal pair. The single greedy proposal passed 26/52 cases across the same briefs, all on equal-sized pairs. Its delivery was 46.23%. Decisions about which method to deploy on other pairs need broader evidence.

## Optimizing a new brief

Take a copy of [the example](../examples/briefs/assembly.json). Use a gear pair from this study. The span in Å must be between 0.5 and 4.5 Å above the starting spacing of that pair in [the grid](../src/nanollm/gears/surface.py). The starting spacings are 57.2 Å for S8–S8, 78.0 Å for either order of the unequal pair and 97.2 Å for S16–S16. Use an axial center of −3 to +3 Å, a load of magnitude 150–2,000 pN nm, 15–60 ps per pitch, a support limit of 3–16 nN and a goal of `delivery`, `tracking` or `reaction`. The sign of the load selects the direction. Keep the time, load and support as integers.

```sh
brief=examples/briefs/assembly.json
# CPU search and a separate stress test
nanollm optimize "$brief" artifacts/uniform --uniform --full-cycle --workers 4
nanollm challenge artifacts/uniform
nanollm view artifacts/uniform.html artifacts/uniform

# For a new request on the model host
nanollm optimize "$brief" artifacts/model --adapter artifacts/snapshots/v1/nanollm-assembly --full-cycle
# Repeat on CPU, using just the prediction saved for that exact observation
nanollm optimize "$brief" artifacts/replay --recorded artifacts/model/search/policy.json --full-cycle
```

The [search command](../src/nanollm/optimize.py) runs only the requested adaptive policy. For the same seed, request and initial distribution, its proposals match the corresponding arm of the deployment comparison on the same host. `--seed` controls design draws, leaving perturbations fixed. `--rounds` sets the number of eight-program batches. The default is four. Each takes 24 short simulations. Refining three finalists costs 15 more. Without `--full-cycle` this is the same 111-trial decision as in the comparison. A separate measurement of the starting pair supplies the model prompt. The final exported pair always undergoes a full nominal engagement cycle.

The optional `--full-cycle` flag spends up to 20 more trials *before* choosing. It simulates the three finalists and the intact central pair for complete cycles under the five refinement conditions. Prefer passing nominal operation, then the number of conditions passed, then robust utility. Break residual ties by ascending program. In this mode a stock assembly can win. The command still saves the best available proposal if all fail. Check `simulation.admissible` in `pair.json` and inspect the failures. These refinement conditions are part of search. Do not include them as new test results.

The `search` folder contains the operating request, version hashes, measured reference and perturbations in `recipe.json`. The model modes add `policy.json`. In `results.json` each step indexes the associated metrics file in program order, then condition order. Its trace shows proposals in sampling order. The final `selected` entry includes any full-cycle decision. A second pass verifies the draws and checks all saved physical results before exporting coordinates. This replay reuses the measured trajectories.

### Why repeat the finalists?

The [paired example](../examples/assembly/qualification.html) uses the S8–S16 brief above, uniform initialization, four rounds and seed 347. The proposal sequence and all scores in the first 111 trials were identical. The complete-cycle option was added **after** seeing the short selection collide. It forms an exploratory example outside the four-method comparison.

| Selection | Program | Nominal run | Completed primary cases | Passed primary cases | Mean delivery with failures at zero |
| --- | --- | --- | ---: | ---: | ---: |
| Four pitches | `018 130 202 301 410` | Collision after 322.59 ps | 5/15 | 2/15 | 9.1% |
| Complete cycles | `048 155 200 306 405` | Completed 800 ps, 70.9% delivery | 13/15 | 8/15 | 38.9% |

The second choice took 20 extra simulations. Only this design passed its nominal qualification. Even it passed just two of the five long qualification conditions. The other three candidates failed all five. The separate 15-case panel includes nominal operation and other related conditions. One example cannot establish a general advantage from the extra compute.

## Can the designer improve a fixed installation?

The first placement evaluation found that none of the 75 intact arrangements passed every short-screen condition for two of the three held-out meshes. This motivates a [separate experiment](../configs/retrofit.json). We specified it after seeing that result and before seeing assembly-policy predictions, tooth intervention results or the aggregate long-cycle scores. It cannot change either selected model.

Use all 72 [complete-cycle requests](motion.md#complete-cycles-on-held-out-meshes) without filtering by feasibility. Lock the mount at the placement adapter's first proposal. Repeat as a separate comparison at the highest-utility mount after screening all 75 original placements. Retain the original span, axial offset, tooth index, support limit, load, speed and objective. On each mount, measure the uncut gears over two pitches. Show the assembly adapter the usual brief at that center. Read only its first two output fields, the tooth edits. Ignore the recommended changes to the installation. Rank the Cartesian product of allowed edits by joint probability.

- H16 uses the same ten recurring paths as S16. The much thicker S32 has the four five-carbon upper and lower paths on every tooth within a 9 Å radial band. Exclude all programs requiring other paths. Use the original graph and capping checks. This leaves 44 × 44 combinations on S8–H16 and H16–S16, and 44 × 12 on S16–S32.
- Compare against the intact pair, uniform proposals drawn without replacement, and the model's proposals reassigned to a different request for the same mesh and mount policy. Shuffle by a nonzero cyclic shift in seeded random order. An eight-proposal method gets the same 36 short conditions per proposal. Pick the first maximum of the original robust utility. Also report the first proposal without search.
- Measure each choice under all four complete-cycle conditions and the same nominal half-step subset. The primary endpoint is the difference in delivered work fraction, zero on failure, between eight model proposals and eight uniform proposals, on the placement adapter's mounts. Use 4,096 paired bootstrap draws within gear pair, signed load and speed. Preserve both anchors and every failure.

This is an exploratory test of transferring the two frozen models together. The new parts, window centers and constraint on what can change all depart from the training task. There is no claim of independence from the earlier placement study.

Run the control, proposal and selection stages on one simulator build. The study checks the intact condition grid against the [original screen](../reports/placement.json) and preserves every edit and trial in `gear_retrofits`. The `predict` stage uses the GPU environment. The remaining commands use the CPU simulator.

```sh
sha=$(python -c 'from pathlib import Path; from atompile.fetch import digest; print(digest(Path("runs/transfer/recipe.json")))')
for step in controls predict screen qualify report verify
do
    python scripts/retrofit_study.py "$step" --plan-sha256 "$sha" --workers 6 || exit 1
done
python scripts/retrofit_study.py verify --plan-sha256 "$sha" --export artifacts/atompile/retrofit
```

### Measured edits at fixed mounts

The [results](../reports/retrofit.json) cover 99,792 two-pitch tests of 2,772 distinct installations with edits, followed by 2,551 full-cycle runs of 589 finalists including step checks. The two panels used 350,122,296 and 219,495,667 integration steps respectively. Each row below covers the same 72 placements chosen by the placement model. Each placement has four complete-cycle tests. The last column averages load work divided by supplied work, counting failures as zero.

| How teeth were chosen | Edited pairs | Passes / 288 | Passed all four / 72 | Delivery |
| --- | ---: | ---: | ---: | ---: |
| Intact | 0 | 70 | 7 | 16.14% |
| One model proposal | 0 | 70 | 7 | 16.14% |
| One random proposal | 72 | 66 | 6 | 15.31% |
| Eight random proposals | 72 | 91 | **14** | 20.17% |
| Eight reassigned model proposals | 69 | 97 | 13 | 22.02% |
| Eight model proposals | 69 | **98** | 11 | **22.12%** |

The first proposal always kept the teeth intact. Trying eight raised the pass count on S8–H16 from 2 to 23 and on H16–S16 from 68 to 75 out of 96 each. All methods failed all 96 S16–S32 tests. Only 19 of 53 nominal passes on the two-pitch screen still passed at the nominal full cycle.

The primary difference against random search was +1.95 percentage points of delivery, with the 5th to 95th percentile interval from +0.09 to +3.85. The corresponding difference in pass rate was +2.43 points [−1.04, +5.90]. Against recommendations taken from other requests on the same mesh the delivery difference shrank to +0.10 points [−1.19, +1.44]. The model supplied a useful short list. There is little evidence that it tailored that list to these individual requests. Random search had the most requests that passed all four tests.

Repeating the experiment at the best uncut placement among all 75 gave 91 passes with model proposals, 87 with reassignment, 76 with random proposals and 70 with intact teeth. The model's advantage over random proposals in delivery was +2.70 points [+0.72, +4.74]. The extra placement search did not improve the final score.

### Replay two installed machines

These examples were selected after seeing the results. Each compares one successful edit with its exact intact counterpart. Use the buttons in the results table to switch between designs, then choose **Peak force**. The highlighted atoms are the closest pair in reduced distance at that instant.

- [S8–H16](../examples/retrofit/s8-h16/comparison.html) kept its axes 80.35 Å apart at a −5 Å axial offset. Proposal 2 changed the follower using code 59, removing 608 sites net. It went from zero passes to four. The nominal peak fell from 10.79 to 4.54 nN, under the 8 nN support limit. The cost was lower nominal delivery, about 73% to 62%. Reassignment found the same edit.
- [H16–S16](../examples/retrofit/h16-s16/comparison.html) had 101.45 Å spacing, −2 Å offset and a 10 nN support limit. Proposal 3 used follower code 60. It saved 800 sites, raised passes from one to three and increased nominal delivery from 25% to 57%. At the wider spacing the edited design still exceeded the limit at 10.91 nN. The intact pair passed that particular test.

The third option in the H16–S16 example shows a [separate run with a revised mounting](revision.md#when-the-short-test-misses-an-impact). The intact and edited options on the original mounts show independent Mac replays. They recovered both selected edits and all 16 pass decisions from the Spark. Peak values can differ across builds. In the second example the unedited nominal peak was 28.64 nN on the Spark and 28.73 on the Mac. The finer step changed the intact nominal run from an overload to a collision. The edited nominal peak shifted from 7.84 to 8.68 nN and remained under the limit.

After [building the reference parts](../README.md#try-it) and contact kernels, run the following from the project root. No model weights or large motion tables are needed for this replay.

```sh
p=examples/retrofit/h16-s16
out=artifacts/replay/h16-s16
nanollm retrofit "$p/request.json" "$out/proposed" --recorded "$p/fields.json"
nanollm retrofit "$p/request.json" "$out/intact" --cuts 0 0
nanollm view "$out/comparison.html" "$out/proposed" "$out/intact" --labels 'Follower 60' 'Intact'
```

A request contains a [moving brief](../examples/retrofit/h16-s16/request.json) and a three-digit action. Its first and second digits index the two five-point position grids. Its third chooses follower tooth 0, 1 or 3. For a new request omit `id` and use `--adapter artifacts/snapshots/v1/nanollm-assembly` on the GPU host or supply two permitted cuts with `--cuts`. With a model, `--budget` accepts 1–8 proposals and defaults to 8. The tool saves the single-observation recording with the design. Replaying it remeasures the intact machine and checks the exact prompt, mount and menus.

`pair.xyz` and `pair.mol` contain the initial coordinates and bond graph. `geometry.npz` includes removed indices and hydrogen caps. `motion.npy` is the nominal trace if the gears engaged. `trials.json` records every proposal and the winning machine’s full-cycle measurements. The tool repeats the nominal run at half the step size for every request. The published aggregate used a prespecified subset for this last check.
