# Can GPT-OSS design all sixteen teeth?

A designer sees a mounting, a torque range and the register between two shafts. It chooses one of four cuts at **every** tooth of a 16-tooth gear. A second player, the tester, chooses one of eight signed output torques at the same time. Neither sees the other's move. Each reply specifies a complete machine and a stress test. There is no list of candidate machines or feedback from earlier attempts.

Try the [shape editor](../examples/assembly/patterns.html) to see the original mounting. We keep that [hollow body, mass, axle and library of cuts](mixed-teeth.md#what-is-allowed-to-change) fixed. The pair weighs 115,570.736 Da. Tooth i gets cut 0, 1, 2 or 3 in the order lower+, lower−, upper+, upper− of the row **left out**. A result is a string of sixteen base-four digits. The first refers to tooth 0. Uneven spacing of voids and irregular teeth are permitted. Neither earns points by itself.

The [CPU game](pattern-tables.md) shows how to play a round from recorded measurements, compare many new patterns and recover the atoms from a word.

## What can change?

The [rules](../configs/whole-pattern.json), [request ledger](../reports/pattern-inputs.json) and [prompt](../src/atompile/whole_pattern.py) fix a within-family comparison. Neither the four test offsets nor their signed torques appear in training. The test angles fall halfway between training angles. All drawings descend from the same gear pair. Both phases and the nominal mounting are already known from other studies. This tests interpolation at new combinations of conditions.

| Partition | Pairs of offsets | Registers per pair | Load bands per site | Signed torques across bands | Requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 8 | 8 | 16 | 38 | 1,024 |
| Test | 4 | 8 | 15 | 36 | 480 |

Apply each offset pair to the shaft spacing of 81.5 Å and axial offset of −5.75 Å. The maximum changes are 0.1 Å and 0.3 Å respectively. Adjacent bands share three of four magnitudes. For example, the first training band uses both signs of 700, 725, 750 and 775 pN nm. The tester may choose either direction. The first test band starts at 712 pN nm. Number placements by offset pair in the published order, then register 0 through 7, then increasing lower torque. A register change of eight tooth pitches would just shift the starting point by one revolution of the eight-tooth driver on this full-turn grid.

For each submitted design, evaluate all eight tester choices. Hold one torque fixed through a nominal follower turn of 16 driver pitches. At each of 256 driver angles find a stationary follower with the original [lag and contact rules](mixed-teeth.md). The error is the required input torque minus half the signed output load. Round to the nearest 0.001 pN nm with ties to even. Cap the magnitude at 3,000 pN nm before squaring. If the pose fails, charge 6,000 squared instead. Average across the angles. Add 6,000 squared once to this average if the drawing fails the center shift bound. A model submission stands even when it fails.

**Primary comparison.** For each request and each paired seed, subtract the supervised designer's worst cost from the self-play designer's worst cost over all eight torques. Average the differences, weighting every request equally. Lower is better. The trained tester does not choose which scores count in that comparison. We will also show the non-adversarial branch, each seed, tester performance, the average over loads and unpenalized errors on complete cases. The 480 questions share only four new displacement pairs. Count those dependencies when interpreting any gain.

## How can we train against that many machines?

At the closest shaft spacing the edited interior remains at least 15.45 Å from the other gear. The largest pair cutoff is 10.2 Å. The [geometric check](../src/nanollm/workshop/pattern_inputs.py) also bounds the angular reach of every tip atom, allowing any lag up to 0.35 tooth pitch. It ignores the axial separation and treats the driver as a solid disk. Across both grids, 236 of 512 angles can involve at most three consecutive variable groups. The other 276 need at most four. Increasing the span only increases the separation here. The fixed atoms remain in the force calculation.

We can tabulate each local combination and add its error to one window around the ring. Assignments on other teeth have the same response at that angle. We still have to choose **one** pattern that works around the entire turn. Use exact cyclic elimination to find the lowest mean cost over all eight loads. Reject the 17,619 designs outside the 0.05 Å center bound. On ties pick the smallest base-four number. This gives supervised targets. A target that minimizes the average need not minimize the worst cost.

The two policies will each start from GPT-OSS-120B. Only rank-16 adapters on the last block's attention projections change. One prompt contains fixed markers for tooth 0 through 15 followed by T for the tester. Each tooth gets its own distribution over four digits. A query sees no earlier answers. For a fixed prompt, the probability of a particular pattern is the product of its sixteen digit probabilities. The tester predicts one digit from 0 to 7, using its change in logits from the original model.

For each of three seeds, teach the designer for four epochs. Copy its weights to two branches. Train one for six epochs against uniform loads. In the other, update both designer and tester for six epochs, treating the opponent as fixed for each gradient. The expected cost sums over every assignment in each local window and every unbalanced assignment in the separate list. The policy gradient can use the exact distribution of drawings under this model. No gradient through the atomic force code is required. Submit the first most likely digit at each position using the last checkpoints.

## What would it have to beat?

Compare with the unchanged checkpoint, both nominal winners, the nearest training winner, the most common training choice at each tooth overall and by register, and the best single pattern for each register across its training games. Distances use only the same register and squared differences in shaft spacing, axial offset and lower torque scaled by 0.1 Å, 0.3 Å and 375 pN nm. Resolve ties by earlier training order or smaller digit. The controls see no test measurements.

After the submissions are frozen, also compute the best repeated tooth, the best period-four pattern including shorter repeats and the best unrestricted balanced assembly for each test request. Mark them as hindsight choices. Each minimizes **mean** cost. None of these establishes an optimum for worst-load cost.

The [verification plan](../configs/whole-pattern.json) calls for a separate nominal control before training, two runs of each placement, full-gear checks on specified submissions and a second angular grid with a finer torque calculation. The score measures smoothness of the rigid stationary input reaction. Establishing efficiency, compliant motion or physical feasibility needs other tests.

```sh
python scripts/workshop/pattern_inputs.py --verify
```

## How do we know the torque tables agree?

First return to the earlier mounting at 81.5 Å, axial offset −5.75 Å and register 5, under ±925 pN nm. This placement belongs to neither split. On the Spark the [multi-load calculation](../src/nanollm/workshop/pattern_forces.py) recovered all 31,232 local combinations of angle, sign and cut assignment from the [original survey](../reports/tooth-loading.json). The [pilot](../reports/pattern-pilot.json) also checked every one of the 512 angular readings on the intact nominal winner `3010100233132320`. There was no change to any rounded torque. Separate runs reproduced both checks. They share the same contact kernel.

At each training mounting, sweep all 38 distinct signed loads in one pass. An angle record starts with a bit mask of active teeth, ordered by increasing index. A table of signed integer errors follows, with a distinct code for each reason a pose could fail. See the [portable reader](../src/atompile/pattern_costs.py) for the exact byte order and the mapping into four-tooth windows. A second process must recalculate the whole table and reproduce every byte before [aggregation](../src/nanollm/workshop/pattern_sweeps.py).

```sh
python scripts/workshop/pattern_forces.py pilot --verify
PILOT=$(shasum -a 256 reports/pattern-pilot.json | cut -d' ' -f1)
for action in record verify check
do
  python scripts/workshop/pattern_forces.py train --pilot "$PILOT" --root runs/whole-pattern --workers 2 --"$action"
done
```

The commands assume an existing summary and fresh raw storage. In a new experiment use `--pack` before `--check` to write a missing summary. Build the [native contact kernel](../AGENTS.md#checks) first. A different compiler or binary can change file hashes.

## How to reproduce the training labels

The [teacher](../src/atompile/pattern_teacher.py) adds the integer costs of all eight tester choices, then solves the ring for one pattern with the smallest sum. It visits tied solutions in increasing base-four order. If the optimum fails the center check it takes the next one. The [label builder](../src/nanollm/workshop/pattern_teacher.py) also adds all the training costs for each register with full-precision integers. The best single balanced pattern for each register is a useful control. A model has to use the extra information in the question to improve on a good fixed answer.

Two checks go beyond solving in both directions around the ring. Every chosen pattern must have the same cost measured against the angular records and the fixed-width windows that the game uses. The period-four hindsight check separately enumerates all 256 strings.

```sh
TRAIN=$(shasum -a 256 reports/pattern-train.json | cut -d' ' -f1)
python scripts/workshop/pattern_teacher.py --root runs/whole-pattern --training "$TRAIN" --workers 2 --verify
```

The verification step uses the reverse elimination order. To create a new set of labels, first run with `--record` in a checkout without an existing teacher file.

## How do the two players answer?

The [token check](../src/nanollm/workshop/pattern_prefix.py) ran on the Spark before fitting. Each of 1,504 distinct requests uses 324 to 332 tokens with its seventeen markers. That gives 334,592 tokens in training and 156,672 on test before padding. For each tooth and load marker, append each allowed digit to the text up to that marker, tokenize the result, and compare the entire prefix and the new token. All **108,288 continuations** kept the original prefix and added exactly the requested digit. Earlier answers never enter this sequence.

The [two losses](../src/nanollm/workshop/pattern_payoff.py) use the same distribution over drawings. For tooth i, multiply the four probabilities of each choice at i through i + 3, wrapping around to the first tooth when needed. Multiply these 256 probabilities by the matching squared torque errors and sum across all 16 windows. Each angle contributes once. To charge for imbalance, add the probabilities of the 17,619 complete patterns outside the limit and multiply by 900. This last step uses all sixteen teeth. The cost unit for both calculations is (200 pN nm)².

A [separate NumPy calculation](../src/atompile/pattern_strategy.py) gathers and adds log probabilities. The [tests](../tests/test_pattern_payoff.py) compare the answers, check each gradient by finite differences and enumerate an example with five binary cuts spanning both ends of the ring. This checks the calculation even when the probability of a forbidden pattern is large.

```sh
python scripts/workshop/pattern_prefix.py --checkpoints "$CHECKPOINTS" --tokens
```

## Fit and verify the players

The final block reads all 17 positions in one pass. The designer uses four rows of the original output head at each of the sixteen cut markers. The tester uses eight at its own marker. Their trainable weights are separate. The [fitter](../src/nanollm/workshop/pattern_fit.py) uses 331,776 trainable parameters per player, a batch size of 16 and a fresh optimizer for each stage. Both branches reload and compare the saved supervised weights. The tester starts at a uniform distribution. To reproduce that exactly, subtract the base scores evaluated on the same batch, in the same order, before converting to double precision.

The [CPU audit](../src/nanollm/workshop/pattern_audit.py) replays each objective from the scores before every update and the original integer cost tables. It checks which games were presented, that the two branches started with identical scores, the initial tester, and the stored means of all the loss terms. A second audit checks the report on a separate run. This checks the recorded losses. Reproducing the optimizer steps would require retraining.

```sh
ROOT=runs/whole-pattern
PREFIX=runs/whole-prefix
MODELS=runs/whole-models
TEACHER=$(shasum -a 256 reports/pattern-teacher.json | cut -d' ' -f1)
python scripts/workshop/pattern_prefix.py --checkpoints "$CHECKPOINTS" --cache "$PREFIX" --record
python scripts/workshop/pattern_prefix.py --checkpoints "$CHECKPOINTS" --cache "$PREFIX" --verify
fit_patterns () {
  python scripts/workshop/pattern_fit.py --root "$ROOT" --teacher "$TEACHER" \
    --checkpoints "$CHECKPOINTS" --output "$MODELS" "$@"
}
fit_patterns --cache "$PREFIX" --fit
fit_patterns --record
fit_patterns --verify
```

Use fresh output locations and a checkout without an existing fit report to record an experiment. The training cache holds 2,264,924,160 bytes of BF16 activations before file metadata. A new run has its own timing and hardware records. Follow the [Spark setup](../AGENTS.md#checks) for the checkpoint and CUDA environment.

## What is fixed before the test?

The [proposal script](../scripts/workshop/pattern_players.py) checks the published training report and all twelve adapters on disk. The unmodified model uses 72 scores per request. Nine designers use 64 each and three testers use eight each, for **322,560 scores** across the 480 requests. Use groups of four requests during prefill and groups of sixteen in the last block in the order in the ledger. We need the original eight load logits as well as the tester's own scores to recover an attack.

The [portable reader](../src/atompile/pattern_choices.py) verifies the scores as finite float32 values, decodes the designs and load requests, counts ties and reconstructs the six controls from training. The first largest score wins. The protocol keeps even unbalanced designs just as proposed. Store the digits, complete scores and file digests together before evaluating any new test condition.

```sh
FIT_SHA=$(shasum -a 256 reports/pattern-fit.json | cut -d' ' -f1)
for stage in record verify
do
  python scripts/workshop/pattern_players.py --models "$MODELS" --output runs/whole-choices \
    --checkpoints "$CHECKPOINTS" --fit "$FIT_SHA" --"$stage"
done
```

The inference and subsequent measurements need a fresh output path for each new study. Use the archived scores for comparisons to the original proposals.

## How will we check the finer angles?

The [full-gear check](../src/nanollm/workshop/pattern_recheck.py) fixes requests 7, 82, 157, 232, 247, 322, 397 and 472, counting from zero. They cover the eight registers at four test displacements. Each uses the signed loads at 887, 912, 937 and 962 pN nm. Keep the first seed’s supervised and self-play answers for each, plus both nominal solutions. These are 32 submissions, including any repeated patterns.

For each submission, rebuild all atoms and compare all 2,048 original readings with the assembled local table. Require matching failures and differences no larger than 0.001 pN nm elsewhere. Next measure all 512 driver angles, starting at zero, and both signs of all four loads. Use 1,401 lags instead of 701. Refine each valid torque bracket by 32 bisections, requiring the final residual to be within 0.00001 pN nm. Repeat with the fine angles in reverse order in smaller batches.

The [comparison](../src/atompile/pattern_grids.py) first takes only the odd fine indices. These recover all 256 original angles, so only the lag solver changes. The even indices add the intervening positions. Compare the original and combined scores without choosing new designs. Only one training seed and one load band enter this check.

```sh
CHOICES=$(shasum -a 256 reports/pattern-choices.json | cut -d' ' -f1)
for step in record verify check
do
  python scripts/workshop/pattern_forces.py test --choices "$CHOICES" --pilot "$PILOT" \
    --root "$ROOT" --workers 2 --"$step"
done
TEST=$(shasum -a 256 reports/pattern-test.json | cut -d' ' -f1)
for step in record verify check
do
  python scripts/workshop/pattern_recheck.py --choices "$CHOICES" --test "$TEST" \
    --root "$ROOT" --workers 2 --"$step"
done
```

Use the actual hashes of the locally committed reports. As for training, run `--pack` before `--check` to create a missing report. The check on the second command uses archived compact readings and the original test contact tables.

## What does the training grid favor?

The [64 training placements](../reports/pattern-train.json) produced **38,016,416 signed local readings**. A second run on the Spark reproduced all 152,098,432 bytes. Across 16,384 angle and mounting pairs, exactly two variable groups were within contact range at 1,003, and three at the remaining 15,381. Each case uses 38 signed loads and all combinations of the relevant cuts. Every local pose passed the stationary checks. Only 32 readings reached the scoring cap. The count refers to local combinations shared by many designs.

Both elimination orders gave the same [1,024 target patterns](../reports/pattern-teacher.json). All were balanced. They include 134 distinct patterns, each with a full sixteen-tooth period. No winning pattern occurs at two different registers. At a fixed register and displacement the sixteen load bands can have several winners.

| Distinct winners over sixteen load bands | Placements |
| ---: | ---: |
| 1 | 17 |
| 2 | 24 |
| 3 | 17 |
| 4 | 6 |

Of 960 moves between adjacent bands, 76 changed the optimal pattern. Adjacent bands share six signed loads. Choosing the same pattern for all bands and displacements at a given register can still be competitive. Here are three ways to answer these **training** questions. Both costs are means across requests, in (pN nm)². For the last column take the costliest signed load on each request before averaging.

| Policy | Exact matches to training targets | Mean cost | Worst-load cost |
| --- | ---: | ---: | ---: |
| Cut 0 everywhere | 0 | 31,214.64 | 34,832.96 |
| One optimized pattern per register | 0 | 30,125.17 | 32,772.29 |
| Optimize the mean for each question | 1,024 | 29,579.31 | 32,329.10 |

The single optimized pattern per register matches 10,929 of 16,384 requested tooth digits. Although it never matches the entire target, its mean cost is only 1.85% higher. That is why the experiment measures torque error separately from imitation. The per-request targets have a combined RMS error of 171.986 pN nm. No pose on those target designs was missing or clipped. [Check the counts](../tests/test_pattern_labels.py) against the submitted records.

These targets depend on the sampling angles. Earlier [Mixed Teeth checks](mixed-teeth.md#what-happened-between-the-sampled-angles) found that choosing an irregular pattern on one grid could make performance worse between those angles. The test measurements use disjoint angles and displacements. A gain here is a training result only.

## Score every proposal

The [scorer](../src/atompile/pattern_results.py) counts every question. For the main contrast, take the maximum of each designer's eight costs and subtract the supervised maximum from the self-play maximum on that same request and seed. Keep the difference as integer sums of squared ticks until the last division. Each seed contributes 480 comparisons. Summing over the eight registers or the four displacement pairs has to reproduce the pooled difference exactly.

On each request, average the three paired differences before counting improvements or regressions. This produces 480 signs. When measuring unpenalized RMS on matched cases, use only those pairs that both balanced and finished all eight loads. Include readings beyond the cap at their measured value for that calculation. A clipped but successful measurement is still a valid pose.

The tester gets a separate report. For each seed, apply its load choices to each of that seed’s designers. Compare the actual cost, the expectation under the tester’s probabilities, the uniform average and the true maximum. A chosen load tied for highest counts as a hit. Exclude flat cases from the hit count and report how many remain.

```sh
CHECK=$(shasum -a 256 reports/pattern-checks.json | cut -d' ' -f1)
for stage in record verify
do
  python scripts/workshop/grade_patterns.py --root "$ROOT" --test "$TEST" \
    --choices "$CHOICES" --check-sha "$CHECK" --workers 2 --"$stage"
done
```

The verification pass reruns the optimizer for all three hindsight policies in reverse elimination order. The [tests](../tests/test_pattern_results.py) exercise rejected patterns, censored and missing readings, ties, fixed-period optima and totals exceeding the capacity of a signed 64-bit integer.

## What did the designers learn on the training requests?

The [training record](../reports/pattern-fit.json) fixes all 12 distinct adapters. Each has 331,776 trainable parameters. The Spark ran the frozen blocks once for 334,592 training tokens. Across the three seeds the CPU check replayed the objectives of 3,072 optimization steps from the saved readouts. The largest difference in a mean objective was below 5 × 10⁻¹⁶.

The table covers the 1,024 **training** requests. A digit match means the same cut as the exact mean-cost winner at one tooth. Costs are mean squared torque errors in (pN nm)², with the largest of eight costs taken before averaging in the last column. Lower is better. Trained policies use equal weights for all three seeds.

| Designer | Digit matches | Mean cost | Worst-load cost |
| --- | ---: | ---: | ---: |
| Original checkpoint | 40.02% | 31,220.48 | 34,871.94 |
| Supervised | 45.84% | 32,298.04 | 35,664.17 |
| Uniform opponent | 42.34% | 31,139.93 | 34,585.73 |
| Self-play | 42.49% | 31,198.11 | 34,569.16 |
| One optimized pattern per register | 66.71% | 30,125.17 | 32,772.29 |

All model proposals met the balance requirement, but **none reproduced a complete training target**. Supervision increased the fraction of correct digits while making the gears worse on both costs. The reward-based branches reduced both costs below the base model. Neither reached the simple register control. Both stopped using cut 2 in every seed. The tester chose load 7, the negative load with the largest magnitude, on 3,065 of 3,072 requests.

The 480 test requests are separate. Retain all policies, including the ones that struggled on training. The main comparison remains self-play against supervision on the maximum cost over all eight signed loads.

## What did the models submit before measurement?

The [sealed proposals](../reports/pattern-choices.json) contain 4,800 full drawings from ten designers and 1,440 load selections from three testers. The ten designers used **940 distinct patterns**. Each supervised player used 171–198 different words across its 480 prompts. The uniform-opponent players used 103–144, self-play used 86–98 and the unchanged checkpoint used 82. The six fixed and lookup rules together used 77 words, including two also proposed by models.

No decision tied for first place in the [322,560 saved logits](../reports/pattern-logits.json.gz) after applicable subtractions. Both reward-based branches avoided cut 2 at every tooth in every seed. The testers chose the negative load of largest magnitude 1,435 times and the next smaller negative load five times. A check in a second process recovered all choices from the recorded readouts. The test measurements do not enter these choices.

```sh
FIT=$(shasum -a 256 reports/pattern-fit.json | cut -d' ' -f1)
python scripts/workshop/pattern_players.py --fit "$FIT" --models "$WORK/whole-models" \
  --output "$WORK/whole-choices" --checkpoints "$CHECKPOINTS" --verify
```

## Did self-play improve the complete gear?

**Yes against supervision, with a qualification.** On the 480 test requests, the three paired self-play seeds cut mean worst-load error by **3.42%** compared with their supervised starting points. Training against uniformly random loads did better than self-play, and the unchanged GPT-OSS-120B did better than either. One fixed repeated tooth gave almost the same score as the unchanged model.

| Choice available before test measurements | Average cost | Worst-load cost | RMS error over all loads, pN nm |
| --- | ---: | ---: | ---: |
| GPT-OSS-120B | 29,988.31 | 33,284.54 | 173.17 |
| Supervised | 32,862.27 | 35,734.17 | 181.28 |
| Uniform opponent | 31,240.85 | 33,890.71 | 176.75 |
| Self-play | 31,787.77 | 34,510.53 | 178.29 |
| Repeated tooth chosen on the nominal mounting | 29,981.03 | 33,306.89 | 173.15 |
| Irregular pattern chosen on the nominal mounting | 35,800.34 | 39,541.18 | 189.21 |
| Nearest training winner | 35,586.72 | 38,889.91 | 188.64 |
| Most common training choice at each tooth | 32,354.98 | 34,921.42 | 179.87 |
| Most common choice at each tooth by register | 35,037.27 | 38,027.21 | 187.18 |
| One optimized training pattern per register | 34,763.06 | 37,493.00 | 186.45 |

Both cost columns are squared torque error in (pN nm)². The second takes the worst of the eight loads on each request before averaging. Average the three seeds equally. All 9,120 submissions including hindsight controls finished all eight loads with no balance penalty, missing pose or clipping. The same 480 questions recur across seeds and methods. The four offsets share many load conditions.

Self-play improved on supervision for 401 requests and regressed for 79 after averaging the seeds within each request. At the three seeds separately, the differences in worst-load cost were −645.14, −1,332.69 and −1,693.11. The difference favored self-play at every offset and seven of eight registers. **The uniform-opponent branch beat self-play on all 480 requests** after averaging the seeds. Against the unchanged model, self-play won five.

The trained tester almost always chose the negative load of greatest magnitude. Against its own designer it found a worst load **614 times in 1,440 plays**. Its average chosen cost was 32,949.66 against a uniform expectation of 31,787.77 and the maximum of 34,510.53. This gives the designer a narrower training opponent than the worst-case evaluation. The [paired results](../reports/whole-pattern.json) and [per-request choices and costs](../reports/pattern-grades.json.gz) keep each individual run.

## Did the teeth need to repeat?

**Sensitivity to the angle grid.** These costs use 16 positions per pitch. [Between those positions](angle-transfer.md#did-the-advantage-survive) the unrestricted optimizer lost its advantage. Increasing the design grid to 64 per pitch retained a much smaller improvement on separate angles.

With the test measurements available, choosing the teeth independently reduced mean squared error by **2.60%** against the best repeated tooth. Each row below optimizes the mean over eight loads. We also measured the resulting worst load.

| Hindsight choice | Average cost | Worst-load cost | Distinct patterns |
| --- | ---: | ---: | ---: |
| One repeated tooth | 29,955.90 | 33,018.03 | 2 |
| Repeating unit of up to four teeth | 29,907.37 | 32,988.10 | 8 |
| All sixteen teeth | 29,176.57 | 31,866.03 | 60 |

**All 480** full-pattern winners used a complete period of sixteen teeth. Each strictly improved the mean over both shorter-repeat controls. On worst-load cost the full-pattern mean winner beat the repeated tooth on 427 requests and lost on 53. When constrained to a repeated tooth the optimizer chose cut 1 on 375 requests and cut 0 on 105.

The [direct check](../reports/pattern-checks.json) reproduced all 65,536 original rounded torque readings on 32 complete assemblies. Doubling the angle count, doubling the number of lag intervals and refining the roots gave the following results on eight requests from the first seed. The largest absolute residual after bisection was below 0.000000021 pN nm.

| Drawing | Worst cost at 256 angles | Worst cost at 512 angles |
| --- | ---: | ---: |
| Supervised | 36,064.01 | 36,188.45 |
| Self-play | 34,478.20 | 34,037.94 |
| Nominal repeated | 33,309.16 | 32,218.69 |
| Nominal irregular | 39,820.17 | 36,217.58 |

This check covers four specified policies. The 60 hindsight patterns were outside its remit. The advantage of irregular patterns on the sampled grid needs a [direct test between those angles](angle-transfer.md), especially given the [earlier reversal](mixed-teeth.md#what-happened-between-the-sampled-angles). The next training test gives each player [measurements of individual edits](tooth-combinations.md).
