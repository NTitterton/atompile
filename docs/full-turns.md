# Full Turns

Can a long-horizon reward change the model’s **first proposal** when every placement is available? A policy choosing between five moves can only reorder the proposals it sees. This study expands the [five-action training game](robust.md#can-gpt-oss-learn-from-the-consequences-of-full-turns) to all **75** legal actions. It also measures how much room there is to improve within the current mounting grid, including on difficult gear pairs.

**[Replay the comparison on a CPU](#score-two-players-offline)** · [All decisions before scoring](https://github.com/NTitterton/atompile/tree/979e5ce4968827a10b7f582ea5446c7cda53b25e) · [Paired measurements](../reports/full-evaluation.json) · [Physical limits](../reports/turn-limits-test.json)

## What did full-turn self-play improve?

**The average fraction of work delivered rose from 14.83% to 15.58%.** This is the [primary comparison](../configs/full-policy.json) on 336 reserved requests. Average the three players’ probabilities, take their first choice, and give zero credit for each failed condition. The paired gain was **0.75 percentage points** with a 90% interval of **0.18 to 1.35**. Giving equal weight to each of the 24 combinations of mesh, load and speed yields a gain of 1.00 point. These intervals capture resampling variation within the same meshes.

| First proposal | Mean delivery | Passed / 1,344 | All four / 336 |
| --- | ---: | ---: | ---: |
| Uniform random, expectation | 11.82% | 267.4 | 31.0 |
| Center | 12.58% | 294 | 35 |
| Original GPT-OSS | 12.31% | 270 | 23 |
| v1 attention adapter | 17.92% | 372 | 58 |
| Short supervision and short duels | 16.45% | 341 | 48 |
| Full supervision | 14.83% | 328 | 49 |
| Full supervision and direct reward | 15.18% | 333 | 47 |
| Full supervision and duels | **15.58%** | **335** | **47** |
| Individual exported checkpoint | 15.52% | 328 | 44 |
| Best mean over 2,700 short trials | 19.20% | 389 | 68 |
| Best long mean with hindsight | 24.73% | 505 | 101 |

The [individual deployment choice](../reports/turn-export.json) was fixed on validation. The v1 adapter still outperformed the new output-only league ensemble by 2.34 points. The league gained 0.41 points over direct reward with the same feedback. That interval just includes zero. The earlier attention adapter, the output-only policies and the exhaustive short simulation control have different training or inference budgets.

**Reliability depends on the unit counted.** Self-play gained 30 individual passes and lost 23. It gained nine installations passing all four conditions and lost eleven. The change in that stricter rate was −0.60 percentage points, with a 90% interval of −2.68 to +1.49. Across all 960 requests, including earlier tests, delivery rose from 14.10% to 14.94% while the number passing all four went from 129 to 124.

On the 305 conditions both passed, credited delivery increased from 62.20% to 63.21%. Mean positive motor work fell from 50.35 to 49.09 eV, with mean load work nearly unchanged at 30.04 and 29.99 eV. Those shared cases account for 0.23 points of the overall gain, added passes for +1.24 and lost passes for −0.72. The changes in delivery by mesh were 44.21% to 46.45% on H16–S16, 0% to 0% on S16–S32 and 0.30% to 0.30% on S8–H16. Almost the entire gain came from the first pair.

The [seven-placement check](disjoint-turns.md#did-the-gain-survive-removing-repeated-trajectories) removes exact physical repeats while keeping the same requests. [Static contact information](contact-fields.md), [fast motion estimates](fast-turns.md) and [asking for five tests](five-probes.md) give the designer different sources of information. These comparisons share a test set. The largest number among them is exploratory.

## Score two players offline

A base installation contains the 960 prompts, frozen states, output adapters and four grades for each move. From an empty working directory, run the following to reproduce the primary result. Use new file names for each run.

```sh
nanollm turns replay --policy full.sft --out sft.json
nanollm turns replay --policy full.league --out league.json
nanollm turns score league.json --against sft.json --trials duel.csv
nanollm turns choose motion.json --policy full-fast-direct
nanollm turns score motion.json --against league.json
```

The CSV contains both choices and their outcomes on every condition. Add `--json` for paired scores. Omitting `--against` uses `220` on the full menu or the first allowed option on the [restricted menu](disjoint-turns.md). The motion policy sees a table of cheap estimates. It scored 20.90% with 76 requests passing all four on the reserved set. That result illustrates the value of giving a model more mechanical information at inference.

## What is fixed?

Use the [frozen schedule](../configs/full-turns.json), the original v1 prompts and the unedited rotors in [AtomPile Machines](data.md#build-atompile-machines). Keep the 5 fs step and the same [four operating conditions](../configs/robust.json) used in the earlier transfer tests. For each placement, run until both gears have covered their joint tooth cycle or until the simulation stops early. A reverse start includes half a pitch for acceleration. Measure work, ratio, phase, reaction, clearance and energy balance. Preserve every failure, including collisions and failed seating. Grade the four conditions with a **single** choice of placement.

| Role | Meshes | Requests | Placements | Grades | Distinct physical runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervision | 5 | 4,800 | 360,000 | 1,440,000 | 75,762 |
| Self-play | Same 5 | 4,800 | 360,000 | 1,440,000 | 75,810 |
| Validation | 2 | 384 | 28,800 | 115,200 | 27,510 |
| Test | 3 | 960 | 72,000 | 288,000 | 43,665 |
| Total | 10 | 10,944 | 820,800 | 3,283,200 | **147,072** |

These are schedule counts. The two fitting roles share 75,675 physical runs. Their union contains 75,897. Use the same solver and compiled kernels across the schedule. Reuse a motion only after confirming all settings, source and compilation records. Apply the prompt’s support limit and objective anew. A scheduled repetition is useful for ranking under different constraints but adds no independent physics evidence. Keep whole gear pairs together when splitting data for a new study.

## What remains reserved?

Order the test prompts within each of 24 cells by the [original transfer rule](../src/nanollm/gears/transfer.py). Each cell holds gear pair, load and period fixed. Earlier complete-turn tests used the first 3, next 3, next 16 and next 4 prompts. The remaining **336 requests** range from one to 30 per cell. Each gear pair contributes 112. Match all four earlier ID sets exactly before accepting this partition.

Use equal weight for each remaining request. Resample whole requests in pairs within each cell, preserving its original count. A cell containing one prompt has no within-cell variation under resampling. Also report the equally weighted average of the 24 cell means as a sensitivity check.

All 960 had short tests in v1. The machine families and some individual trajectories are familiar. What is new is evaluating the selected designs on the final 336 combinations of request and mounting menu. Report performance on all 960 separately. Choose the models and freeze the decisions before opening any new test grades. Use only the two validation pairs to select a checkpoint.

The [seven-option check](disjoint-turns.md) removes all long trajectories from six earlier test schedules and eliminates exact repeats within the reserved panel. The original 75-option comparison remains primary.

S8–H16, H16–S16 and S16–S32 refer to existing rigid gear models. The driver follows prescribed motion. A perfect choice on this grid establishes a bound for these options and these operating conditions. It says nothing about the best achievable design after editing teeth, changing supports or allowing different speeds.

## Recover the schedule

Use the [v1 snapshots](../README.md#use-the-v1-snapshots) under `artifacts/snapshots/v1`. The builder recreates the placement grid, compares every setting with the supplied geometry and checks the IDs against earlier decisions. Both computers recovered the [same set of addresses](../reports/full-menu.json), with SHA-256 `9b7336e4e30d86dbc37a03bb57ac8ac2e358d466822312cef7a74abc57b36d9e` for the report.

```sh
python scripts/full_menu.py
python scripts/full_motions.py validation
python scripts/full_motions.py validation --measure --workers 2
python scripts/full_motions.py validation --verify
```

Repeat with `train` for both fitting roles and `test` for the three test meshes. The simulation needs the [compiled kernels](../AGENTS.md#checks). A command without `--measure` or `--verify` prints the plan and exits. Add `--reuse runs/league-motions/CONTEXT` to both commands for a compatible, complete earlier measurement directory. Repeat this option for other runs using the same compiled solver. The order of the inputs is part of the run identity. Every overlapping measurement must match exactly. A run with a different build gets a different directory.

Workers use short exclusive locks on groups of twelve settings, and register one result per unique setting. Multiple invocations with the same settings can share work on one computer. Verify when all have finished. A completed worker can have passed over settings that another process still holds.

## Which part of training benefits from longer runs?

Fix the [model comparison](../configs/full-policy.json) before opening the new test measurements. Use the original **GPT-OSS-120B** checkpoint’s final hidden states on all four sets of prompts. Keep the 2,880-dimensional input fixed. Fit a rank-64 update to the 75 output rows for legal three-digit placements, **189,120 trainable parameters** in each policy. Use the original logits including the log partition over the rest of the vocabulary. This is an output-layer fine-tune of the base model. The earlier [attention-tuned v1 policy](training.md#held-out-placement-results) is a separate reference. No proposal list or short simulation result beyond the trial already written into the prompt is given to the new policy at inference.

For each request and code, form a vector of credited deliveries, one per operating condition. Replace an inadmissible delivery with zero. Define utility as 75% of the mean plus 25% of the minimum. Two sources of feedback use the same formula. **Short** uses all 36 original two-pitch stresses. **Full** uses the four full-cycle cases. They differ in stress settings as well as duration.

| Policy | Supervised target | Next stage |
| --- | --- | --- |
| `short.sft` | Short | Stop at supervision |
| `full.sft` | Full | Stop at supervision |
| `short.league` | Short | Duel on short stresses |
| `short.transfer` | Short | Duel on full cycles |
| `full.league` | Full | Duel on full cycles |
| `full.direct` | Full | Use own full-cycle utility without an opponent |

1. Start each pair of supervised fits with identical parameters, using seeds 617, 1279 and 8029. Normalize the input scale by its RMS over the 4,800 supervised prompts. Target the softmax of the 75 utilities divided by 0.08. When all placements fail every condition, use the resulting uniform target. Minimize cross-entropy to this target plus 0.15 times the negative log probability mass on legal codes. Use eight epochs, batches of 96 and AdamW with learning rate 0.0007, weight decay 0.01 and a maximum gradient norm of one.
2. Continue each fit into its two specified arms with identical starting parameters. Train on the 4,800 self-play prompts for eight epochs with the same optimizer settings except for a fresh optimizer and learning rate 0.00015. Draw 16 independent moves per prompt at unit temperature. For a duel, draw the rival’s moves from the current policy half the time and otherwise from a uniformly sampled earlier snapshot, choosing the opponent once per prompt. The supervised checkpoint is the first snapshot. Add one after every epoch.
3. The duel payoff is half the difference in utilities plus half a weighted verdict. Compare the two deliveries in each condition. Award +1 or −1 beyond a 0.01 absolute margin and zero within it. Use 75% of the mean verdict plus 25% of the verdict between the two worst deliveries. The direct control gets its own utility. Use a leave-one-out baseline within the 16 samples, KL penalty 0.03 to the supervised policy, entropy bonus 0.005 and legal-mass penalty 0.05. Keep separate streams for shuffling and sampling both players.
4. Use the final checkpoint for each comparison. Average the three conditional probability distributions and choose the most likely action, rounding to ten decimal places and taking the earlier code on a tie. Report individual seeds. For deployment, select one `full.league` checkpoint by mean full-cycle delivery on the two validation pairs, taking the earlier seed in a tie. This export choice does not change the three-seed comparison.

The primary comparison is the change in delivery from `full.sft` to `full.league` on the **first proposal** on 336 requests. Use the mean of the four cases including failures. Report the 5th and 95th percentiles of 8,192 paired resamples as described above. Count individual passes and the number of requests passing all four. Also report differences in work on common passes and failures by gear pair. The full grid can distinguish cases in which no placement passed from failures of the selected action.

Compare with the other training arms, the original v1 proposal, the unmodified base model, center code `220`, a uniform random draw evaluated in expectation, the best short mean delivery and the best original short league score. The last two use 75 × 36 short tests. An upper bound uses the greatest mean full-cycle delivery among all 75 actions with hindsight. A second upper bound counts requests with a single placement passing all four conditions. These can favor different actions. Keep test grades out of every selection.

## What information does each player get?

A player sees its request. Each request is a design brief with a trial measurement, plus a menu of 75 placements. There are 10,944 requests, 2,829,263 input tokens with the original tokenizer and 820,800 choices. The 36 short tests include nine mounting positions, two loads and two speeds. These results provide training feedback or a separate search baseline. They are hidden from the new language policy at prediction time.

| Role | Short tests | Individual passes | Placements passing 36 | Requests with such a placement |
| --- | ---: | ---: | ---: | ---: |
| Supervision | 12,960,000 | 5,319,609 | 17,164 | 1,414 |
| Self-play | 12,960,000 | 5,288,035 | 17,180 | 1,398 |
| Validation | 1,036,800 | 368,601 | 233 | 61 |
| Test | 2,592,000 | 1,097,828 | 4,089 | 241 |
| **Total** | **29,548,800** | **12,074,073** | **38,666** | **3,114** |

A placement in this table means a request and an action. Many request constraints refer to the same trajectory. A failure earns zero credit even if work was delivered. A pass can also carry zero credit, so keep the pass flag.

To make this model comparison reproducible on a CPU, retain the following lossless tables.

- [Prompt states](../reports/full-states.json) use 54,534,580 bytes. Store the exact 2,880 BF16 components as float32, 75 original logits in menu order, the log sum of exponentials for all remaining tokens, and their maximum. Only the 75 logits can change. These two scalars recover the full-vocabulary denominator and identify when the top token lies outside the menu. All 10,944 recomputed log denominators equal the original values at float32 precision. The inputs let someone refit the final layer. New prompts or changes to earlier layers still require a full forward pass through the model.
- Prompts, IDs, cohort membership, position and mechanical specifications use 819,710 bytes. The prompt ID is the hash of the exact text. All tables within a role use the same order.
- [Short labels](../reports/full-short.json) use 41,948,725 bytes. Store the credited delivery and pass bit for each action and condition, plus the original short league score for each action. Full-cycle measurements are held separately.

The two [independent reconstructions](../reports/full-replay.json) agreed on every pass bit and delivery. The Spark copy supplies the reference tables. Of 820,800 short composite scores, 161 differed on the Mac by at most 1.12 × 10⁻¹⁶. No winning code changed, before or after rounding. The state and prompt files were byte identical.

To rebuild the inputs from the v1 placement cache and the Machines snapshot, run the following from the repository root. The first command needs the checkpoint's cached projections. The second reads the original short trajectories. For the third command copy an independent build's `short` directory and `short.json` to `runs/second-build`. The reference files must be in `runs/full-inputs`.

```sh
python scripts/turn_inputs.py states
python scripts/turn_inputs.py short
python scripts/turn_replay.py runs/second-build --out runs/my-comparison.json
```

## What changed with full-turn training?

The two training stages use **75,897 distinct motions**, including 28,625 recovered from earlier studies. Across the two sets of 4,800 requests these supply 2,880,000 pass checks. Only 2,300 supervised requests and 2,275 self-play requests have any placement that passes all four conditions. The limiting pair was S8–S16 with three such requests in supervision and two in self-play. See the [motion ledger](../reports/full-train.json), [training limits](../reports/turn-limits-train.json) and [self-play limits](../reports/turn-limits-play.json).

The [18 fits](../reports/full-fits.json) use the same frozen GPT-OSS-120B representation. The six supervised fits and twelve continuations together took 7,200 optimizer updates. The nine duel policies saw 5,529,600 pairwise comparisons, including the short-feedback controls. Three direct policies saw the same number of proposals per fit, with no opponent. Both machines agreed on all 27,840 [submitted first choices](../reports/full-choices.json) for the 960 test requests, counting all controls. We recorded these before scoring the requests.

| Validation policy | Mean credited delivery | Individual passes / 1,536 | All four / 384 |
| --- | ---: | ---: | ---: |
| Unmodified model | 7.68% | 179 | 16 |
| Short supervision | 12.73% | 288 | 24 |
| Short supervision and short duels | 13.75% | 313 | 26 |
| Short supervision and full duels | 13.66% | 310 | 18 |
| Full supervision | 12.36% | 280 | 26 |
| Full supervision and full duels | 13.80% | 313 | 23 |
| Full supervision and direct reward | 13.69% | 321 | 26 |

Self-play after full supervision added 33 individual passes on validation but lost three requests with complete coverage. The two self-play ensembles made for their own feedback lengths had the same count of individual passes. These are averages of probabilities across the three seeds before choosing a move. For deployment, validation selected the individual checkpoint **full.league.8029** with 13.67% mean credited delivery, 314 individual passes and 20 passes on all conditions. The three-seed comparison remains the primary analysis.

The comparison with explicit physical information is important. The [geometry policy](../reports/coordinates-full.json) that trained directly on full-turn rewards achieved 20.90% mean delivery and complete coverage on 51 validation requests. The same architecture reached 19.38% and 39 requests with supervision alone and 17.75% and 32 requests with the league. These controls cannot establish whether those differences carry over to other gear pairs.

## Trace a grade to the underlying simulation

Each split has a motion table. The `train` motion table is shared by supervision and self-play. In a request's full-cycle row, the element `motion[action][condition]` is a zero-based row number in that split's motion table. Both `delivery` and `passed` have the same shape. Each motion also has a token derived from its settings. The compressed CSV for archival replay is sorted by this token. Its line numbers differ from those of the motion table.

The [label builder](../scripts/turn_labels.py) reconstructs all four operating conditions from the brief, checks every motion against the solver's recording rules and calls the kinetic referee for each combination of support limit and goal. A second check applies the physical limits independently. For example, a peak reaction of 7 nN satisfies an 8 nN limit and fails a 6 nN limit on an otherwise identical motion. Both requests refer to the same reading.

After verifying a completed run, archive its physical measurements and then check the portable copy on a machine without the compiled solver. Replace `CONTEXT` with the run identifier printed by the simulation. For earlier or independent experiments use separate `--cache` and `--out` locations.

```sh
python scripts/turn_labels.py validation --raw runs/full-turns/validation/CONTEXT
python scripts/turn_labels.py validation
```

## Where is the grid too restrictive?

For each request, consider the 75 placements and list which ones pass each of the four conditions. The lists answer two different questions. Can the designer meet each condition on its own? Can it meet all four without changing the mounting? This is an analysis of the available choices. It uses no policy predictions.

The [validation simulations](../reports/full-validation.json) covered 27,510 physical runs. Of these, 11,556 reached the end and 15,954 stopped on collision. Applying the limit in each request gave 13,968 passes in 115,200 grades. Only 1,079 of the 28,800 placements passed all four conditions.

| Validation pair | Requests | At least one condition impossible | Each possible, no common choice | One placement passes all four |
| --- | ---: | ---: | ---: | ---: |
| B8–S8 | 192 | 73 | 30 | 89 |
| B8–S16 | 192 | 187 | 5 | 0 |
| Total | 384 | 260 | 35 | 89 |

For **32** of the 35 conflicts, two conditions already have no placement in common. The other **three** require at least three conditions to expose the conflict. The [full breakdown](../reports/turn-limits-validation.json) counts every minimal set of conflicting conditions, so one request can appear in several sets. The table counts each request once.

The two pairs also need different mechanical improvements. On B8–S8, setting aside the reaction limit alone would admit a common placement for 52 more requests. On B8–S16 it would admit just one. Setting aside both reaction and clearance would admit 71. In the other 121 cases on B8–S16 every placement still has at least one early stop or energy failure. These counts diagnose the limits on a fixed set of trajectories. All reported grades retain every requirement. Changing the support mechanics would require new simulations.

Recompute these counts with the [analysis script](../scripts/turn_limits.py) and either the local training cache or the Full Turns snapshot. Set `TURN_SHA` to the trusted digest of the dataset manifest.

```sh
python scripts/turn_limits.py validation --verify
python scripts/turn_limits.py validation --dataset artifacts/experiments/full-turns --sha256 "$TURN_SHA" --verify
```

### Which failures could a better policy fix?

In the [held-out runs](../reports/full-test.json), 17,526 of the 43,665 trajectories completed, 26,040 stopped on collision, 76 could not seat and 23 slipped. Completion alone does not ensure a pass. Of 288,000 grades, 55,485 passed. Of 72,000 placements on 960 requests, 6,588 passed all four. These were concentrated in 268 requests. Applying the [same test](../reports/turn-limits-test.json) to the 336 reserved requests gives the following breakdown.

| Pair | At least one condition impossible | Each possible, no common choice | One placement passes all four |
| --- | ---: | ---: | ---: |
| H16–S16 | 8 | 3 | 101 |
| S16–S32 | 112 | 0 | 0 |
| S8–H16 | 108 | 4 | 0 |
| Total | 228 | 7 | 101 |

On H16–S16 all 11 remaining requests would become feasible without the support limit. On S8–H16, seven requests would become feasible without the minimum separation check, and 55 without both minimum separation and support limits. Removing the gates can identify a mechanism to improve. The reported grades keep every gate.

On S16–S32 **every** reserved request lacked even a placement that completed all four trajectories with valid energy accounts. The same was true of 56 requests on S8–H16. Selecting more carefully among the same choices cannot solve these 168 requests. A change in the range of allowed installations, the parts or the commanded operating point would require a new test.

## Does short self-play concentrate on too few moves?

The [first six fits](../reports/full-fits-short.json) used the original 36 short tests. Each supervised run made 400 updates. Each continuation made 400 more with 614,400 matches. Together the three seeds used 2,400 updates and 1,843,200 matches. Only the rank-64 output update changed. The original forward passes through GPT-OSS supplied the prompt states.

The table compares **one proposed placement per request** on the [384 validation briefs](../reports/full-validation-short.json) from B8–S16 and B8–S8. These rows evaluate the short trials. The two search rules have access to all 2,700 short grades per brief. The two trained choices use the three-seed average and only the prompt as input.

| Choice | Mean delivery | Pass all 36 | Distinct codes | Most frequent choice |
| --- | ---: | ---: | ---: | --- |
| Center | 24.44% | 7 | 1 | `220` on 384 |
| Base GPT-OSS | 27.29% | 1 | 1 | `202` on 384 |
| Supervised | 31.62% | 6 | 31 | `021` on 70 |
| Supervised then self-play | **34.00%** | **1** | **7** | `102` on 307 |
| Search by original short league score | 44.99% | 61 | 73 | `131` on 18 |
| Search by short mean delivery | 48.99% | 57 | 69 | `002` on 20 |

Self-play increased average delivery by 2.37 percentage points and reduced the number of successes under all 36 tests by five. The drop in variety is also visible in the individual policies. They picked 24–29 different codes before play and 6–8 afterwards. Each of the three continued policies passed all 36 tests on only one validation request. The best short league search found all 61 such requests. Even choosing the highest mean from the full table misses four of them. Report both metrics whenever robustness matters.

Run the following on the checked inputs. Keep a separate copy of the receipts under `--reports` and a new `--out` for independent training. The experiment stores the original scaling factor separately from the weights so that a continuation starts from the same parameters.

```sh
python scripts/turn_learn.py short
python scripts/turn_learn.py short --verify
python scripts/turn_choices.py short
```

## Does the request change the answer?

A useful reference for the short league model is the code it uses most often. Holding `102` fixed for all 384 validation prompts gives **34.28%** delivery, slightly higher than the model's **34.00%**. This particular code was identified on validation. The single code with the highest short mean on the separate 4,800 supervised requests is `002`. It gives **33.47%** on validation. Constant choices are strong here.

On the 4,800 supervised requests, the squared norm of the mean final hidden state is **96.77%** of the average squared norm of the individual states. A large shared component is unsurprising given the common task and closing instructions. This observation by itself does not show why the policy uses so few codes. Test the following [separate study](../configs/turn-variation.json) after seeing short validation but before examining the full-cycle test. Leave the original comparison and export rule intact.

1. Let `u` be a unit vector along the mean supervised prompt state. Split each state into its projection onto `u` and its perpendicular remainder. Across supervision, let `r` be the sum of squared lengths of the remainders divided by the sum for the projections. Scale the projection by 1, √r or r. This keeps the original shares, makes the two parts equal in total power, or exchanges their shares. Apply RMS normalization to each variant. Only the trainable update sees this change. A fixed linear map can be absorbed into the first low-rank matrix after training.
2. Cross these three inputs with two objectives. The delivery game is unchanged. In the pass game add one to supervised utility for passing every condition. When exactly one player passes all conditions, award that player +1 and the other −1. Otherwise play the original game. This tests whether explicitly prioritizing robust designs helps beyond adjusting the input.
3. Fit on the two horizons separately. Retain the matched seeds, initial weights before scaling, training budgets, action set and probability averaging rule. Reuse the original delivery runs where the training is identical. Record the most frequent training action for every policy. Compare with using it on every validation or test request. Also compare with the single actions that maximize mean delivery, pass count, and utility on supervision alone. Break ties by menu order.
4. Report all results without selecting a new model. The main outcome is the number of all-pass first choices on the remaining 336 requests with full supervision and full self-play. Record mean delivery, including failures, alongside it. Use three paired comparisons. Change the input from the original to exchanged shares. Then prioritize passes at the exchanged shares. Finally compare that league with its own supervised starting point. The earlier short trials are a diagnostic. Distinguish these findings from the primary Full Turns experiment.

### Short feedback and the shared direction

The [additional fits](../reports/variation-short-fits.json) used 9,216,000 more matches and 12,000 updates. The three treatments assigned the supervised mean direction 96.79%, 50.00% or 3.21% of the total squared input magnitude. The first number includes both the average projection and its variance. All 12 ensemble decisions use the same three seeds. Each column below describes 384 validation requests using short trials.

| Shared direction | Objective | Stage | Codes used | Most common | Pass all 36 | Mean delivery | Hold training mode fixed |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 96.79% | Delivery | Supervised | 31 | `021` × 70 | 6 | 31.62% | 32.81% |
| 96.79% | Delivery | League | 7 | `102` × 307 | 1 | 34.00% | 34.28% |
| 96.79% | Pass | Supervised | 18 | `122` × 108 | 0 | 31.91% | 32.81% |
| 96.79% | Pass | League | 4 | `102` × 173 | 0 | 33.53% | 33.47% |
| 50.00% | Delivery | Supervised | 26 | `102` × 79 | 10 | 33.31% | 32.81% |
| 50.00% | Delivery | League | 7 | `102` × 310 | 1 | 34.05% | 32.81% |
| 50.00% | Pass | Supervised | 17 | `102` × 113 | 0 | 32.67% | 32.81% |
| 50.00% | Pass | League | 8 | `102` × 237 | 2 | 33.50% | 32.81% |
| 3.21% | Delivery | Supervised | 37 | `122` × 63 | 7 | 34.73% | 32.81% |
| 3.21% | Delivery | League | 10 | `102` × 181 | 7 | 34.62% | 34.28% |
| 3.21% | Pass | Supervised | 26 | `042` × 76 | 6 | 33.14% | 33.47% |
| 3.21% | Pass | League | 9 | `102` × 170 | 6 | 33.26% | 33.47% |

The last column always uses the action the corresponding model picked most often on supervision. The most common validation action is shown separately. Choosing one code for the whole training set by mean delivery, number of complete passes or utility gave `002` in all three cases. On validation that constant passes all trials on just one request and delivers 33.47% on average.

Exchanging the shares gave the delivery league six more all-pass requests than the original league. It still missed 54 of 61 possible. Its own supervised starting point got the same count and delivered 0.12 points more. Giving all-pass outcomes explicit priority did not improve the top result on either measure here. All 61 possible successes come from B8–S8. No choice in the B8–S16 menu passed every short stress.

The [decision table](../reports/variation-short-choices.csv.gz) has one row per validation and test request. All 86,016 entries across models and controls were identical on the Mac and Spark. The [report](../reports/variation-short.json) also checks an alternative inference path with the projection absorbed into the weights. Arithmetic in float32 changed four of 221,184 individual decisions across the supervised, validation and test inputs. Maximum absolute logit error stayed below 0.000058. Use the original calculation order in [the decision script](../scripts/variation_choices.py) for exact replay.

```sh
python scripts/variation_fit.py short
python scripts/variation_fit.py short --verify
python scripts/variation_choices.py short
pytest -q tests/test_turn_records.py
```

### Did emphasizing the changing part of the prompt help?

The [three planned comparisons](../reports/full-evaluation.json) under `cohorts.reserved.variation.full_to_full` use all four passes as their main endpoint. Exchanging the relative power of the two components moved complete coverage from 47 to 46 and delivery from 15.58% to 15.90%. Emphasizing passes at that scale exchanged seven successful requests for seven others, leaving coverage at 46 with 15.89% delivery. Its own supervised starting point passed 53 at 16.04%. All three paired intervals for the change in complete coverage include zero.

The original league proposed `100` on 147 of the 336 requests. Repeating this most frequent training code on **every** request scored 16.01% and passed 51. The comparison gives little evidence that varying the proposed code with the prompt helped the original league on these three meshes.

## Inspect the 75 possible mountings

Open [all 960 test requests](../examples/drive/turns.html) from a local checkout. Start with the 336 reserved requests to see how full-turn self-play changed the first proposal after supervision. The 26 choices of policy include the individual GPT-OSS export, the v1 adapter, the two five-proposal games and three models combining language with estimated motion. Switch the challenger to **Motion and language · direct reward** to find failures that a model with a scan could avoid. Inspect both proposed placements before choosing the best result with hindsight.

The panel is ordered by the absolute difference in delivery. The largest examples illustrate how a change happens. The top table includes every request in the selected group. The paired interval is computed over requests, including all zeros. Comparing many policies after seeing the scores does not give a new independent test.

```sh
python scripts/turn_view.py --verify --dataset artifacts/experiments/full-turns
```

Open [the validation comparison](../examples/drive/turns-validation.html) from a local checkout. Compare the short-trained geometry policies on full turns for 384 validation requests. The default switches from supervision to self-play. Delivery fell by 0.40 percentage points, with a paired 90% interval from −1.37 to +0.52. The number passing all four fell from 38 to 33. These two examples use just the printed geometry and the central trial. No language-model state enters their predictions.

Read the overall comparison first. The request list puts the largest absolute differences first so you can investigate where the changes come from. These examples are deliberately extreme. Each grid shows one follower orientation. The columns and rows give the actual shaft spacing and axial offset. **Select any code** for its four trials, including support peaks, clearance, tracking and all reasons for zero credit. Try a neighboring placement with the arrow keys or switch orientations with Page Up and Page Down. Hindsight selects the highest mean over all four motions. Sometimes that still includes a failure.

The [builder](../scripts/turn_view.py) checks the geometries, operating conditions and credits against the motion and score tables. It embeds the work fractions in double precision. The separate display of forces and timing uses single precision. Pass flags come from the original full-precision calculations. To reconstruct the validation comparison from the cache, use the first command. Add `--dataset artifacts/experiments/full-turns` to read a published snapshot in place of the cache.

```sh
python scripts/turn_view.py --practice --out examples/drive/turns-validation.html --verify
pytest -q tests/test_turn_view.py
```

## Recover a committed entry

The [entry reader](../scripts/turn_entries.py) joins the saved decisions by prompt ID without loading any test rewards. Exporting a player from this record needs only the checkout and its basic dependencies. It requires no model download. To see the short-feedback and interpolated-reward entries that were available while the long runs were still in progress, use the preview.

```sh
python scripts/turn_entries.py --preview
python scripts/turn_entries.py --preview --list
python scripts/turn_entries.py --preview --entry all/coordinates-short/geometry.league --out runs/short-coordinate.json
python scripts/turn_entries.py --preview --entry seven/field-short/contact.league --out runs/short-contact.json
```

The prefix `all/` covers 960 requests with 75 moves each. The prefix `seven/` covers 336 requests with seven allowed moves each. Each output is a JSON object from request ID to a three-character code. The exporter refuses to overwrite an earlier submission. The preview includes **210 named entries with 173 distinct choice vectors** on the large menu, and 60 distinct entries on the smaller menu. Repeated controls and different seeds can make identical choices. This counts whole vectors, so two entries that differ on just one request count separately.

The full record adds every full-feedback arm, the five-probe histories and the separate seven-option controls. For each search, check the five probes for legality, distinctness and a shared opening between adaptive and fixed play. Verify that the submission came from those five and that shared controls give identical answers across experiments. For the deployment choice, recover the validation winner from the three individual full-league policies.

Use `python scripts/turn_entries.py --write` once at the end of an original run after all of its proposals are committed. Verify a published record with `python scripts/turn_entries.py` and add `--list` to see its names. The record stores a digest of every decision file and every ordered answer vector. The [seven-option analysis](disjoint-turns.md) explains why these panels have different meanings.

## How to interpret a gain

The [score report](../scripts/turn_results.py) reads the decision files for the original study and both follow-ups before joining any new test grade. Each row represents one request. A successful condition counts once, and a successful request requires passing every condition with the same chosen placement.

The comparison breaks the change in delivery into three signed terms. Sum the change on shared passes, add delivery on newly passed conditions and subtract delivery on lost passes. Divide each sum by **all** evaluated conditions. The sum of those contributions has to recover the primary difference. For the shared passes alone also compare the fraction delivered, load work, positive input work and net motor work. A shift in the mean among a policy's own passes can come entirely from gaining or losing harder requests.

Each pair of policies uses the same draws. Sample whole requests with replacement within each gear pair, commanded load and pitch period. Report the result over all requests and separately the mean of the 24 cell averages. No independent draws of the 75 candidate moves are involved. The interval measures variation over requests on these meshes, with shared physical settings and a fixed simulation model. It does not measure uncertainty over new gear families.

The [revision comparison](revision.md#prospective-comparison) shares no prompt or exact brief with the 960 test requests. Its schedule overlaps at **8,339** of its 8,791 physical settings. Check those readings by token. The [five-choice comparison](robust.md#can-gpt-oss-narrow-the-search) shares 96 exact requests and 4,428 comparable grades. Check both flags and delivery, leaving any smaller time-step repeats separate.

## Build or check a local snapshot

The [dataset card](../cards/full-turns.md) documents the five tables. Once the full measurements are checked, the [packager](../scripts/full_package.py) copies the data, upstream notices, input hashes, solver records, protocol and action mapping. Use a fresh output directory.

```sh
python scripts/full_package.py
python scripts/full_package.py --verify
```

To check a copy independently of the run directories, use the trusted SHA-256 of its manifest in `TURN_SHA`. The [checker](../scripts/check_turns.py) reconstructs the physical addresses from all the briefs, rechecks each stored measurement, recalculates the full-cycle rewards, verifies the frozen model states by digest and replays one ordered pair of actions per request in both directions. Checking stored data requires neither a compiled gear solver nor model inference. It cannot prove that a different integration or physical model produces the same results.

```sh
python scripts/check_turns.py artifacts/experiments/full-turns --sha256 "$TURN_SHA" --out runs/checked-turns.json
python scripts/check_release.py artifacts/experiments/full-turns --sha256 "$TURN_SHA"
```

## Try the placement questions offline

The CPU wheel includes the [test questions](../examples/drive/turn-questions.parquet). The [reader](../src/nanollm/gears/turn_exam.py) verifies the Parquet digest and checks that each printed request agrees with the recorded operating conditions. Exporting reads no grades. Each JSON line contains just the ID, prompt and legal codes. The two comparison files illustrate the required submission format.

```sh
nanollm turns export questions.jsonl
nanollm turns choose center.json
nanollm turns choose fixed.json --code 102
```

Generate exactly one code for each of the 960 IDs, preserving zeros on the left. Use a JSON object mapping each digest to a string. Avoid changing a policy after inspecting evaluation results. The [five-choice exam](robust.md#can-gpt-oss-narrow-the-search) has 96 of these prompts and a smaller action set. It also gives each of its players the short-screen results of the five proposals.

### Replay GPT-OSS on a CPU

The [replay command](../src/nanollm/gears/turn_head.py) computes new probabilities from the 960 saved final hidden states of [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). Try changing the strength of a learned update. These commands run without Torch, a network connection or any simulation grades.

```sh
nanollm turns replay --index 3
nanollm turns replay --index 3 --policy log.league --strength 0.5
nanollm turns replay --index 3 --policy log.league --out answers.json
nanollm turns replay --index 3 --policy short.sft --seed 617 --top 75 --json
nanollm turns replay --index 3 --policy full.league --seed 8029 --out deployed.json
```

On the third prompt the base picks `202` with 62.85% probability **conditional on drawing a legal action**. Only 2.43 × 10⁻¹⁴ of its next-token probability lies on those 75 tokens. The three `log.league` adapters put 99.40% there on average. Their top choice `101` has 21.40% conditional probability. That moves the centers 0.75 Å closer and changes the tooth offset from 3 to 1. Neither probability estimates the chance that the gears work.

| Training feedback | After supervision | After self-play |
| --- | --- | --- |
| [Full cycles and four disturbances](#what-changed-with-full-turn-training) | `full.sft` | `full.league` |
| [Two pitches and 36 disturbances](#which-part-of-training-benefits-from-longer-runs) | `short.sft` | `short.league` |
| [Stationary scans with linear interpolation](fast-turns.md) | `original.sft` | `original.league` |
| [Stationary scans with log energy and derivatives](fast-turns.md#why-change-the-interpolation) | `log.sft` | `log.league` |

Use `full.direct` for the direct reward control and `short.transfer` for self-play over complete turns after short supervision. Without `--seed` the command averages conditional distributions for 617, 1279 and 8029. Set `--strength` between 0 and 1 to multiply the LoRA update before adding it to the original 75 logits. At zero every adapter returns the original base distribution. The other 201,013 rows remain unchanged. Their log partition supplies the rest of the probability mass. The [saved states](../examples/drive/turn-states.parquet) and [menu](../examples/drive/turn-tokens.json) are bound to the questions and token IDs in the [feature record](../reports/full-states.json). Each output adapter updates 189,120 parameters.

Two computers recovered all **38,400** submitted decisions across the [short](../reports/heads-short.json), [scan](../reports/heads-scans.json) and [full-turn](../reports/heads-cycles.json) checkpoints. This covers 30 individual adapters and ten ensembles. Verify with `python scripts/export_turn_heads.py short scans cycles --verify`. Only these exact prompts can reuse the frozen states. For new requests or a model with attention updates, run the model on the [Spark](training.md#run-one-design-on-the-spark). For a new placement brief on CPU, try the geometry policies below.

### Expand one checkpoint for PEFT

Choose any individual training seed. A three-seed mean acts on probabilities, so loading a single adapter will give different rankings. The following commands write the two standard PEFT files to a new directory and then read them back to answer all 960 questions. No transformer weights are needed for either step.

```sh
nanollm turns expand my-adapter --policy short.league --seed 617
nanollm turns replay --adapter my-adapter --out expanded.json
nanollm turns replay --policy short.league --seed 617 --out compact.json
cmp expanded.json compact.json
```

Expansion folds the training scale into the input matrix, restores the 201,088 output rows using the saved token IDs and checks the result. Use `--controls weights` to read the compact file from a directory. The command verifies its digest before use. The emitted 52 MB adapter has the same format as the [selected league adapter](#export-one-model-for-inference). Run a single adapter at a time with the specified GPT-OSS-120B revision and the original [prompt format](../src/nanollm/posttrain/text.py).

With the training extra installed, [check PEFT itself](../scripts/check_turn_peft.py). This loads each expanded adapter with PEFT on the CPU. The frozen projection supplies the saved base logits for the 75 candidates and a constant for each other token. The check requires every excluded output to retain that constant. It compares the remaining scores with an independent double-precision calculation. This isolates the adapter from variations in the transformer’s inference kernels.

```sh
python scripts/check_turn_peft.py --groups short scans cycles --out runs/peft-check.json
python scripts/check_turn_peft.py --adapter my-adapter
```

The [original check](../reports/peft-replay.json) and [12 new adapters](../reports/peft-cycles.json) recovered all 28,800 individual choices with PEFT 0.22.0 on macOS and Linux. The largest absolute logit difference was 0.0000383 on both. A separate test compared the expanded files byte for byte with the training framework’s exporter.

### When does precision change a choice?

There were two numerical near ties. All reported scores use the original frozen choices. The weight files and the codes in those submissions stayed unchanged.

* On request 311, `full.sft.8029` picked `241` in training precision. A double-precision calculation preferred `221` by 0.000000102 in probability. The new full-turn reader now multiplies the two factors in training order using float32 before normalizing. PEFT, the compact reader and the original network all selected `241` on both computers. The [double check](../reports/heads-cycles.json) keeps this disagreement. The selected deployment checkpoint agrees at both precisions.
* On request 425, the `spatial.sft` control chose `011` in the original training code. The next-best code, `001`, was behind by less than 0.000000012 on both computers. A NumPy implementation of the same network put `001` first. Reloading the [exported weights](../reports/coordinates-full-export.json) in Torch reproduced the original probabilities exactly. For the hidden-state controls only, the exporter records a different NumPy choice if the two actions differ by at most 0.000001 in **both** implementations. A larger disagreement stops the export. The geometry policies supplied with the CPU reader all matched exactly on the first choice.

### Ask a trained policy for a physical placement

The fourteen geometry policies in the CPU installation read the printed request and score its 75 legal mounts. They require neither Torch nor a network connection. Try one of the bundled prompts, or pass a plain-text brief in the [same format](../src/nanollm/gears/coordinate_inputs.py) with `--prompt request.txt`. The rankings are conditional action probabilities, so a high probability does not certify a design.

```sh
nanollm turns design --index 413 --policy short-conditional
nanollm turns design --index 413 --policy short-sft --top 75 --json
nanollm turns choose supervised.json --policy short-sft
nanollm turns choose challenged.json --policy short-conditional
nanollm turns choose long.json --policy full-direct
```

The first command proposes code `302`. In this request that puts the centers 81.35 Å apart, moves the follower by −4 Å along its axis and selects tooth offset 3. The last digit indexes the list 0, 1, 3. In another request the same code can select a different position.

| Short training | Available policies |
| --- | --- |
| [Supervision, direct gradients and symmetric self-play](#did-physical-coordinates-help-on-the-short-validation-panel) | `short-sft`, `short-direct`, `short-league` |
| [Training against disturbance testers](stress-play.md) | `short-uniform`, `short-global`, `short-conditional`, `short-oracle` |

For any name in the table, replace `short-` with `full-` to try the corresponding designer trained over complete turns. The [coordinate](../reports/coordinates-full-export.json) and [tester game](../reports/stress-full-export.json) exports verify the new models. The oracle policy trained against the recorded worst test for a sampled placement. Like all the others it sees only a prompt at inference. The [placement](../reports/coordinates-short-export.json) and [stress](../reports/stress-short-export.json) weight records pin each three-seed ensemble. To train a new designer from the public data, see [the Machines recipe](#train-directly-from-the-public-machines-edition).

To put any of these policies on [fresh CPU simulations](../examples/drive/README.md#test-a-new-mounting-under-load), use `nanollm turns simulate`. This measures an installation directly from the bundled CAD files. It can also run 180 short trials to choose among five poses before measuring complete turns.

## Play all 75 moves

Install the `rl` extra. The [parallel environment](../src/nanollm/turn_duel.py) lets both agents choose a placement before either receives feedback. The default split is `play`. Choose `role="train"` to use the supervised prompts. The learning API rejects held-out data. With a verified snapshot, one CPU can run either a full-cycle or short-feedback game without loading the transformer.

```python
import os
from nanollm import rl
from nanollm.gears.turn_arrays import CODES
from nanollm.turn_duel import TurnDuel

duel = TurnDuel.open(
    "artifacts/experiments/full-turns",
    sha256=os.environ["TURN_SHA"],
    horizon="cycles",
    states=True,
)
views, info = duel.reset(options={"index": 0})
print(rl.text(views["left"]))
print(views["left"]["moves"].shape, views["left"]["hidden"].shape)
moves = {"left": CODES.index("102"), "right": CODES.index("220")}
_, reward, terminated, truncated, results = duel.step(moves)
print(reward, results["left"])
duel.close()
```

- Each view contains the text as bytes, 75 legal codes, the action mask, steps remaining, 33 [request fields](../src/nanollm/gears/coordinate_inputs.py) and eight physical features of each placement. The optional `hidden` field has 2,880 values. The only simulation observation before play is the trial already in the text. Each player has its own copy.
- Submit the **index** in `CODES`. For example, index 36 selects `220`. Each side sees its own pass flags, credited deliveries and utility after both moves. Rewards sum to zero. For one Gymnasium learner, use `env = rl.Against(duel)` to play against a random opponent, or supply a function of the opponent view and a NumPy random generator.
- With `horizon="short"` there are 36 conditions. Across all 4,800 self-play briefs in a temporary short-only snapshot, `102` against `220` had 3,076 wins, 1,090 losses and 634 ties. The mean left reward was 0.11782948. Replaying the two-player interface with saved GPT-OSS states matched the array calculation on every request. This is a training check.

## Refit from the snapshot

The [standalone trainer](../scripts/fit_turns.py) uses CPU Torch and a local copy of Full Turns. No original model, solver, prior training directory or network service is needed. It learns the same rank-64 output update for each of the three seeds. Run the following from a checkout with the training dependencies. Use distinct output paths.

```sh
python scripts/fit_turns.py runs/my-league --sha256 "$TURN_SHA" --policy full.league
python scripts/fit_turns.py runs/my-supervisor --sha256 "$TURN_SHA" --policy full.sft
```

Other arms are `short.sft`, `short.league`, `full.direct` and `short.transfer`. Both full-only arms above read full-cycle labels for supervision. Only the first also reads the self-play rewards. The transfer arm uses short supervision followed by full-cycle self-play. The script never loads test or validation rewards.

- `train-SEED.safetensors` and, where applicable, `play-SEED.safetensors` hold the two low-rank factors. To resume, use the `scale` in `training.json`. To predict, add `((hidden @ A.T) @ B.T) * scale` to the saved 75 native logits, applying the scale last in float32.
- `validation.json` and `test.json` map prompt digests to three-character strings. Keep leading zeros. Each decision averages the three conditional distributions before choosing a code.
- `training.json` records the manifest digest, Torch version, settings, weight digests, learning curves, total duels and hashes of the decisions. The outputs are specific to the model, readout and action mapping recorded with Full Turns.

### Does refitting reproduce the same policy?

Before collecting all the long runs, we made a temporary input-only snapshot containing the prompts, states, short grades and the two required configuration files. Both machines received identical data. [Each new short league](../reports/portable-short.json) played 1,843,200 matches. The Spark used CPU Torch 2.12.1 with the CUDA build and the Mac used Torch 2.9.1. This comparison changes hardware and software together.

| Independent retraining | Files matching all bytes / 6 | Identical epoch logs / 48 | Same validation answers / 384 | Same test answers / 960 | Short validation delivery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spark | 6 | 48 | 384 | 960 | 34.00% |
| Mac | 0 | 0 | 340 | 899 | 34.11% |

The reference is the original Spark experiment in each case. Both retrained policies passed all 36 conditions once on validation. Loading either set of saved weights on the Mac **reproduced every decision for that set**, including the Spark decisions. The differences arose while fitting. The [comparison script](../scripts/turn_refit.py) reads short validation outcomes and checks test choices without reading test scores.

## Export one model for inference

The [exporter](../scripts/turn_export.py) uses the validation winner of the three single full-cycle leagues. It writes a rank-64 PEFT adapter targeting `lm_head` in `artifacts/experiments/full-head`. The [adapter card](../cards/full-head.md) describes the inference contract. Only 75 token rows in the output factor may be nonzero. Explicitly check that all 201,013 remaining rows are zero and verify the original tokenizer using every placement code.

```sh
python scripts/turn_export.py
python scripts/turn_export.py --verify
pytest -q tests/test_decoder.py -k placement_only_peft
```

For a new release, finish the fits and freeze all decisions before building the archive. Prepare the direct full-cycle controls with `python scripts/export_turn_heads.py cycles` and verify all three control groups. The exporter requires all 30 compact checkpoints, ten arms with three seeds each. These allow separate tests of the simulator horizon, the type of feedback and reward approximation. The root PEFT adapter and the compact control for its seed must produce identical PEFT files. The [interpolation study](fast-turns.md) explains the two sources of estimated rewards.

The exported adapter absorbs the input scale into A. Check logits and decisions on all 10,944 recorded prompts. The [selected adapter](../reports/turn-export.json) preserved all 10,944 choices including 960 proposals on test prompts. The maximum absolute change in a logit was 0.0000496. Both computers built the same manifest. This tests the saved final hidden states. The separate unit test exercises PEFT with a miniature GPT-OSS network, checks every excluded row and verifies rejection of an altered weight. Neither check re-runs the full transformer.

## What if each code is converted to a physical position?

Consider `102`. The first digit takes one spacing step from the left edge of the request's window. It can select a different center distance on the same machine when the window changes. The second digit takes the first offered axial position, which also varies. A final linear layer predicting code tokens directly has to learn this mapping. A policy can instead compare physical placements with a common scoring function.

The [coordinate comparison](../configs/placement-coordinates.json) tests three models after observing the short validation results above and before any of these new fits. These are placement selectors. The model scores a menu of legal actions with a shared nonlinear function. This output cannot be used as a standard language-model LoRA. A deployment with GPT-OSS would read the last hidden state and pass it and the printed request to the selector.

| Input | Per-candidate spacing and axial position | Common numeric context | GPT-OSS-120B prompt state |
| --- | --- | --- | --- |
| `index` | Centered menu indices | Yes | Yes |
| `spatial` | Positions in Å relative to rotor size and alignment | Yes | Yes |
| `geometry` | As in `spatial` | Yes | No |

All three get the same tooth offsets and the explicit trial reading at the center. All see the request's two gear labels, sizes, period, load, support limit, objective and mounting window. Read these from the text. No policy sees unprinted trial results, proposal scores or answers at inference. Apply the same scoring network to each move. Permuting the candidate rows must permute the predictions. Check the physical inputs against all 820,800 mechanical addresses.

Learn a separate 64-dimensional projection of each input, add the projections and use SiLU, a 32-unit layer with SiLU and a scalar score. Center the language states on the supervised mean and divide by one common RMS. Start with equal probability on the menu. Use short and full feedback separately, with the original soft targets and eight supervised epochs followed by either eight direct policy-gradient epochs or eight epochs of league play. Use the same seeds, utility and opponents as the original comparison. All actions are legal, so there is no vocabulary penalty. The three policies using a particular representation and feedback source share their supervised starting point for a given seed.

Compare full-cycle delivery of the spatial league with each of the other two leagues, with supervision alone and with direct policy gradients. Use the same 336 reserved requests and paired uncertainty rule. Also report the 960-request panel, each seed, complete passes, work on shared passes and the earlier output-layer update. Keep short and long feedback separate. The input effect within this comparison is the difference between the two GPT-OSS selectors. Changing from the original output adapter also changes the architecture and optimizer.

### Did the physical positions help on the reserved requests?

**They helped most as a standalone geometry model.** With a frozen GPT-OSS representation, the league trained on indices reached 17.74% and the league trained on physical positions reached 13.54%. The paired difference was −4.21 points with a 90% interval of −5.61 to −2.80. On 257 common passes the two versions averaged 64.65% and 65.00% delivery. The physical version added 26 passes and lost 115. This is largely a difference in choosing a position that passes.

| Input to the selector | Full supervision | Direct reward | Full self-play | All four after self-play / 336 |
| --- | ---: | ---: | ---: | ---: |
| Indices and GPT-OSS | 17.35% | 16.85% | 17.74% | 60 |
| Positions and GPT-OSS | 13.49% | 13.73% | 13.54% | 45 |
| Positions alone | 18.76% | 18.68% | 18.54% | 64 |

The [paired estimates](../reports/coordinates-evaluation.json) for the league with positions and GPT-OSS were −5.00 points against the league using positions alone, +0.05 against its own supervision and −0.19 against direct reward. Only the first interval excluded zero. Indices also led physical positions with short rewards, 16.81% to 13.78%, and with long rewards across all 960 requests, 16.70% to 13.09%. Individual full league runs scored 17.42%, 17.03% and 17.44% for indices versus 13.99%, 13.90% and 13.39% for positions, in seed order.

The input matters in context. Adding information about [which atoms would touch](contact-fields.md#did-the-contact-at-the-proposed-position-matter) to the physical positions changed the outcome substantially.

### Use the coordinate policies without Torch

The [exporter](../scripts/coordinate_export.py) combines the three seeds of each treatment into a single file. It checks each weight and requires identical native probabilities after restoring every tensor from the file. A second calculation with NumPy checks all 75 probabilities and must reproduce every geometry-only choice. The [precision audit](#when-does-precision-change-a-choice) covers the controls that also need the GPT-OSS state. It does not read any test rewards. For one feedback horizon this covers nine policies, 12,096 choices and 907,200 probabilities.

```sh
python scripts/check_coordinates.py
python scripts/coordinate_fit.py short
python scripts/coordinate_choices.py short
python scripts/coordinate_export.py short
python scripts/coordinate_export.py short --verify
```

Run these commands in a training checkout with [the input cache](#what-information-does-each-player-get) and the [coordinate audit](../reports/placement-coordinates.json) in place. Each run uses the specified training split. Choose `full` for the second set of fits once the full training and validation measurements are available. The export command reads saved models and writes `artifacts/coordinate-policies/` and a record under `reports/`.

The geometry control uses only the printed request. It takes about 58 kB for all three seeds. The other selectors also require the final GPT-OSS vector and take about 2.3 MB each. The [reader](../src/nanollm/gears/coordinate_picker.py) accepts NumPy inputs. With a recorded policy, pass `player.act` an observation from the [two-player environment](#play-all-75-moves).

```python
import json
from pathlib import Path
from nanollm.gears.coordinate_picker import CoordinatePicker
from nanollm.gears.turn_exam import questions

record = json.loads(Path("reports/coordinates-short-export.json").read_text())
model = record["policies"]["geometry.sft"]
player = CoordinatePicker.open(
    Path("artifacts/coordinate-policies") / model["file"],
    mode="geometry",
    sha256=model["sha256"],
)
choice = player.choose(questions()[0]["prompt"])
print(choice.code, choice.span_angstrom, choice.axial_angstrom, choice.tooth_offset)
```

The three digits describe the placement within that request's mounting window. Interpret the probabilities as how often the model would select each action under sampling. They do not estimate the chance of passing the mechanical tests.

### Train directly from the public Machines edition

A small experiment can start from just the 758 MB [Machines dataset](../RELEASE.md). The [standalone trainer](../scripts/fit_coordinates.py) learns a policy for all 75 mounting positions from the printed geometry, load and trial observation. No model weights, cached hidden states or new simulations are required. Use a new output folder for each fit.

```sh
uv sync --frozen --extra train --extra hub
. .venv/bin/activate
python scripts/download_v1.py machines
python scripts/fit_coordinates.py runs/geometry-league
python scripts/fit_coordinates.py runs/geometry-supervised --objective sft
```

The first fit uses eight supervised epochs followed by eight epochs of self-play. Each epoch uses 4,800 requests and 50 updates per seed. Supervision and play have separate requests. The second fit stops at supervision. Use `--objective direct` for the policy-gradient comparison with the same number of sampled moves as self-play. In the two-stage runs the short simulator provides 25,920,000 grades from 9,600 requests, 75 moves and 36 tests per move. Each grade gives zero for failure and the fraction of supplied work delivered to the load otherwise.

```python
from pathlib import Path
import json
from nanollm.gears.coordinate_picker import CoordinatePicker
from nanollm.gears.turn_exam import questions

run = Path("runs/geometry-league")
fit = json.loads((run / "training.json").read_text())
player = CoordinatePicker.open(
    run / "policy.safetensors", mode=fit["variant"], sha256=fit["sha256"]
)
question = questions()[0]
choice = player.choose(question["prompt"])
print(choice.code, choice.span_angstrom, choice.axial_angstrom, choice.tooth_offset)
```

The `validation.json` and `test.json` in each run map request IDs to three-character codes. The trainer checks every decision with the exported model. The v1 path reads only the ID and prompt from each validation and test question. The 36 short tests are a training signal. They can miss failures that emerge after a complete turn.

To add GPT-OSS states, use the separate [Full Turns snapshot](#build-or-check-a-local-snapshot) with a trusted manifest digest. Choose `--variant spatial` for physical coordinates or `--variant index` for menu indices. These fits read a frozen GPT-OSS representation and train the selector on top of it. For a trained language-model output adapter, [refit the output layer](#refit-from-the-snapshot).

```sh
python scripts/fit_coordinates.py runs/spatial-league \
  --dataset artifacts/experiments/full-turns --sha256 "$TURN_SHA" \
  --variant spatial --objective league --feedback full
```

### Did physical coordinates help on the short validation panel?

The [27 short fits](../reports/coordinates-short-fits.json) used 10,800 parameter updates, including 5,529,600 matches for the designer league. Each entry below uses the three-seed average. All 384 requests have 75 legal proposals. Of those requests 61 have a placement that passes all 36 tests. Count the failures as zero when comparing average delivery.

| Input | Supervised delivery | All 36 | League delivery | All 36 | Direct gradient delivery | All 36 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS plus indices | 36.38% | 9 | 35.54% | 4 | 35.81% | 7 |
| GPT-OSS plus coordinates | 33.26% | 8 | 33.74% | 2 | 33.85% | 7 |
| Coordinates alone | **38.42%** | **26** | **36.87%** | 3 | **38.52%** | **22** |

**The simpler control led on both measures after supervision.** Within the GPT-OSS pair, adding absolute physical information to the move features reduced average delivery. Using coordinates alone improved the results even though it removed the much larger projection of the prompt state. Both comparisons concern the [short runs on two validation meshes](../reports/coordinates-short.json). The league reduced the number of complete successes for every input choice. See [the separate test against a player that chooses disturbances](stress-play.md).

The Spark produced all 27 reference fits. The Mac restored the trained policies and recovered all [48,384 choices](../reports/coordinates-short-choices.csv.gz), including each individual seed. The nine [portable ensembles](../reports/coordinates-short-export.json) were byte identical on both computers. Independent training can still yield different parameters. On each host the standalone Machines trainer reproduced that host's own geometry league weights and all 48 epoch summaries.

## Can the model spend a budget of five tests?

[Five probes](five-probes.md) extends the comparison to a player that receives 36 short readings on each of five chosen placements. Its opponent independently tests five placements. Each submits one position to the same full-turn referee.

## Can the policy use atomic structure directly?

The [contact field study](contact-fields.md) adds energy, force, clearance and torque measurements at fixed poses to the coordinate network. Its controls include an average field that identifies a gear pair but cannot distinguish one of its mountings from another. It keeps the original comparison unchanged.

The [Fast Turns study](fast-turns.md) instead uses the full static scan to estimate all four motions per placement. It has its own screening budget and evaluation.

## Can the teeth change too?

The [joint design experiment](joint-design.md) takes the S8–H16 requests where the intact gears struggled and lets the model change the shape of either gear. The nominal mounting menu stays fixed. A new set of installation errors supplies the scores.
