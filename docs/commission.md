# Adjust an installed motor

Can a model use a brief test run to set up a large drive better than an engineer who picks one configuration and keeps it? A previous [motor comparison](motion.md) found that the compact S16–S32 pair with both rotors relieved passed 49 of 64 warm trials. In the remaining 15 it missed the second-half speed target. That observation motivated this [follow-up](../configs/commission.json).

This is a specialist for a known 16-tooth driver and 32-tooth follower. The model can adjust spacing and axial position and keep or undo the follower cut. It cannot invent new chemistry, change the guide, turn up the motor or drop the load. The separate [4:1 experiment](four-to-one.md) tests transfer. None of its three models can use this specialist's updates.

**For the tested motor, keep `111`.** The unchanged installation passed [52 of 64 three-turn trials](#what-happened-over-three-turns). The validation winner passed 41. The saved model is useful for studying why a promising adjustment failed on the longer test.

## What the model sees

The installation starts near 140.7 Å spacing and 4 Å axial offset. Hold input torque constant at half the signed output reference load. The follower turns against viscous resistance and its axis can translate against a 100 N/m spring. A pitch period of 150 ps sets the starting speed. Both gears have inertia and can change speed.

Measure the initial alignment and observe eight nominal pitch periods with both rotors relieved. The model sees the signed load, alignment and a short summary of speed, work, clearance, tracking, support force and travel. The simulator withholds the starting tooth and interaction diameter. These vary along with the alignment. All alternatives use the same draw. A drive begins afresh each time.

| Digit | 0 | 1 | 2 |
| --- | --- | --- | --- |
| First, spacing correction in Å | −0.4 | 0 | +0.4 |
| Second, axial correction in Å | −1.5 | 0 | +1.5 |
| Last, follower | Stock | Relieved | Unavailable |

The unchanged installation is `111`. For example, `011` brings the shafts 0.4 Å closer while retaining both tooth edits. The three-digit codes are single GPT-OSS tokens. Their meaning is specific to this task.

## How selection works

| Split | Installations | Load magnitudes in pN nm, both directions | Duration per program |
| --- | ---: | --- | --- |
| Supervision | 128 | 630, 1,170 | 4.8 ns |
| Play | 96 | 685, 1,015 | 4.8 ns |
| Validation | 32 | 765, 1,125 | 4.8 ns |
| Test | 64 | 720, 1,080 | 14.4 ns |

One ideal follower revolution takes 32 pitch periods. Each measurement must pass the existing [motor checks](../src/nanollm/transmission/coupled.py), including whole-run and second-half throughput. A failure scores zero. For a pass, utility is 85% of the load work relative to the ideal plus 15% of the fraction delivered to the load. Cap both terms at one. Work extracted from stored energy counts toward input when computing efficiency.

Use the selected GPT-OSS-120B placement adapter as the starting point. Recompute the last four decoder blocks above cached prompt states. Verify the reconstruction against unmodified GPT-OSS before loading the parent. Train attention and output LoRA for six supervised epochs, using the first highest-utility code and excluding all-tie cases. A legal-output penalty uses the full vocabulary. The baseline engineer picks one code by mean utility across the 128 training installations.

The best validation checkpoint, including initialization, enters eight epochs of self-play. Each window has 16 matches per epoch. Flip a fair coin for each opponent between the current policy and one uniformly drawn from the snapshots available before this epoch. The signed reward is half the win sign plus half `tanh(3 × utility difference)`. Each match uses the other 15 as its baseline. A penalty limits drift from the starting policy and a small entropy bonus encourages exploration. The simulator measures each possible action once per installation. The policies sample their choices online.

Select the earliest checkpoint with maximum mean greedy validation utility across all stages. Save its adapter and seal all test decisions before measuring 96-pitch performance. The primary comparison is mean capped work relative to ideal with failures at zero, against keeping `111`. Resample complete installations within signed load 8,192 times. Also compare a single training-selected program, independent uniform sampling, and the expectation if the selected actions were permuted among the windows. A per-installation oracle sees the test results and provides a ceiling.

Repeat all 18 choices on 16 specified test windows at 10 fs instead of 20 fs, and again from rest with the original time step. Neither repeat changes any decision. These numerical checks measure sensitivity to the step and starting condition. The rotors remain rigid and the contact force is approximate.

## Before model fitting

All 320 installations have an eight-pitch reading. The first 256 also have a complete 18-action table. The [input check](../scripts/commission_model.py) verified 4,928 records totaling 1,125,120,000 integration steps before fitting the specialist. Only the reading is available for each of the 64 held-out installations at this stage.

| Fitting split | Installations with a choice that changes utility | Mean of the best utility per installation |
| --- | ---: | ---: |
| Supervision | 116 / 128 | 0.8080 |
| Play | 91 / 96 | 0.8429 |
| Validation | 32 / 32 | 0.8957 |

The last column is an upper bound from full information. A policy sees a short reading before deciding. The **best single program** over the 128 training installations was `111`. The fixed program and the unchanged control therefore make identical choices and represent one comparison.

## What changed during training

The [fitting record](../reports/commission-fit/fit.json) covers 48 supervised updates on 291,696 tokens and 48 self-play updates on 291,672 tokens. The policies played 12,288 duels. All 20 cached input comparisons had zero discrepancy.

| Checkpoint | Mean validation utility | Decisions on 32 validation installations |
| --- | ---: | --- |
| Placement parent | 0.6636 | All `111` |
| Supervised epoch 5 | **0.6724** | 28 × `021` and four × `011` |
| Every self-play epoch | 0.5898 | All `021` |

The supervised checkpoint advanced by a margin of 0.0088 over keeping the original setting. Self-play lost all variation in its greedy response. Its best updated checkpoint is the first epoch under the tie rule.

On the [64 sealed test decisions](../reports/commission-fit/sealed.json), the selected adapter always retained the relieved follower. It chose `021` on 56, `011` on seven and `121` on one. Only eight of its decisions can distinguish it from always applying `021`. The 96-pitch trials determine whether those corrections help.

## What happened over three turns

The [three-turn results](../reports/commission.json) reverse the small validation advantage. Compared with leaving the installation unchanged, the selected model lost **14.83 percentage points of target work** on average. The 95% paired interval spans −24.55 to −4.80 points. This measure credits work up to the target on each pass and assigns zero to every failure.

| Policy | Warm passes out of 64 | Mean work credit |
| --- | ---: | ---: |
| Keep `111`, also the training rule and parent | **52** | **71.20%** |
| Supervised epoch 5, selected by validation | 41 | 56.37% |
| Self-play epoch 1, always `021` | 40 | 55.08% |
| Reassign the selected actions at random, expectation | 40.53 | 55.81% |
| Draw any legal code uniformly, expectation | 29.78 | 40.63% |
| Pick the best after seeing each outcome | 63 | 87.00% |

**Small wins were outweighed by outright failures.** The selected model earned more credit in 36 comparisons and less in 21, with seven ties. It rescued five installations and lost 16 that previously passed. On the 36 where both passed, mean work delivered increased from 97.69 to 98.78 eV, the share delivered rose from 91.54% to 92.06% and mean peak support force fell from 4.05 to 3.90 nN. Looking only at those successes would miss the largest effect.

| Signed load in pN nm | Keep `111` | Selected | Selected failures |
| ---: | ---: | ---: | --- |
| −1,080 | 16 / 16 | 7 / 16 | 9 tracking |
| −720 | 15 / 16 | 10 / 16 | 6 tracking |
| +720 | 5 / 16 | 8 / 16 | 3 tracking and 5 late speed |
| +1,080 | 16 / 16 | 16 / 16 | None |

All 12 failures of the unchanged installation involved a second-half speed below 90% of target. Adjustment reduced the number of late-speed failures to five. It also introduced **18 excursions beyond the 0.30-tooth tracking limit**, 15 under negative loads. These groups describe where this model failed. Choosing edits by inspecting these four rows would require an independent test.

On the 16 installations repeated at a finer time step, the selected model passed 11 at 20 fs and 12 at 10 fs. Keeping `111` passed 14 at both steps. Across the 288 repeated choices, three changed from pass to fail and three in the other direction. For the selected `021` at installation 33 the second-half speed crossed the cutoff from 89.36% to 90.04%. Starting from rest at 20 fs gave nine passes for the specialist and ten for `111`.

### When did the adjusted gears lose tracking?

The eight-pitch reading in the prompt describes the **unchanged** motor. What would a second short test have shown after adjustment? We [replayed both programs](../reports/commission-timing.json) for every installation after the study, kept every step and rescored the first 8 and 32 nominal pitch periods. For each duration we used its own work target and second-half speed interval. All 128 full results matched the original hashes. The first eight periods of all 64 unchanged runs also reproduced the short observations.

| Time allowed | Keep `111` | Selected | Selected tracking failures | Selected passes lost by 96 periods |
| --- | ---: | ---: | ---: | ---: |
| 8 pitches, 1.2 ns | 33 | **45** | 0 | 20 |
| 32 pitches, 4.8 ns | **47** | 41 | 18 | 1 |
| 96 pitches, 14.4 ns | **52** | 41 | 18 | 0 |

The eight-pitch score favored the adjustment. **All 18 tracking failures began after that cutoff.** The first crossing of the 0.30-tooth bound ranged from 9.26 to 31.92 nominal periods, with a median of 21.70. Seventeen of those 18 drives had passed every check at eight periods. Conversely, 22 unchanged drives that failed the short test passed the long one.

By the end of the first nominal turn, all 18 excursions were already visible. The specialist trained and validated over that duration. A longer run alone cannot explain its loss on fresh installations. Between one and three nominal turns, one adjusted drive recovered and one slowed below the limit. Both the 32- and 96-pitch totals are 41, with two different outcomes underneath.

To repeat the timing check on the original CPU build, first complete the study below, then run

```sh
python scripts/commission_timing.py --workers 8 --exact --report reports/commission-timing.json
```

On a different CPU, omit `--exact` and write to a new path. That mode still requires identical step counts and failure lists. It checks the peak tracking error, late speed, work credit, load work and peak force at absolute and relative tolerance 10⁻⁶.

## Reproduce the study

Use the [two Spark environments](training.md). Build the [large part graphs](motion.md) and the placement adapter first. From the checkout root run

```sh
.venv/bin/python scripts/commission_trials.py --workers 12
.venv/bin/python scripts/commission_trials.py --verify
.venv/bin/python scripts/commission_model.py inputs
.models/bin/python scripts/commission_model.py fit
.models/bin/python scripts/check_adapter_commission.py
.venv/bin/python scripts/commission_model.py verify
.venv/bin/python scripts/commission_trials.py --test --workers 12
.venv/bin/python scripts/commission_trials.py --test --verify
.venv/bin/python scripts/commission_report.py
.venv/bin/python scripts/commission_report.py --verify
```

Only the two `.models` commands need the full checkpoint. The PEFT check also requires the PEFT package. Raw results live in `runs/commission`. Each trial records its source recipe, applied program and hash. The AtomPile checker restores each raw measurement from Parquet, derives inertias from the atom graphs and verifies the motion, energy, prompts, decisions and all league rewards.

## Export the atoms and bonds

From a checkout with the original gear files and [compiled kernels](../README.md#try-it), use a fresh directory for each machine. This command uses a manual code and runs on the CPU.

```sh
nanollm commission examples/commission/motor.json artifacts/manual-motor --code 111
```

A request specifies measured spacing `span` and axial offset `axial` in Å, signed reference load `load` in pN nm, starting tooth `start` and contact-diameter multiplier `scale`. The latter two are needed by the simulator. They never enter the text directly. Change `--code 111` to `--adapter artifacts/snapshots/v1/nanollm-commission` to make a live choice with GPT-OSS. A live run also saves `prediction.json`. Replay it with `--recorded path/to/prediction.json`. The reader rejects different menus, observations or visible inputs.

The command always remeasures the short warm observation. Use `--condition half` or `--condition cold` to perturb the subsequent long run. The output directory contains

- `commission.json` with the reading, text, chosen code, explicit edits, alignment, admissibility checks and work registers.
- `pair.xyz` and a V3000 `pair.mol` with the corresponding positions and bonds. The geometry of a pair that failed to seat uses the nominal insertion pose.
- `geometry.npz` with atomic numbers, body and initial coordinates, zero-based bonds, source indices and edited sites.
- `motor.npz` for a seated pair, with labeled columns, integration steps and motion. The saved trace keeps every 75th step plus the middle and both endpoints. Use `--stride 1` for all steps. The checks always use the full trajectory.

### Repeat a model adjustment without the GPU

The [example](../examples/commission/motor.json) is test window 0. The [saved motor decision](../examples/commission/prediction.json) came from the seven-adapter Spark session. To compare it with the unchanged installation, run the `--code 111` command above and the following with the same input.

```sh
nanollm commission examples/commission/motor.json artifacts/adjusted-motor \
    --recorded examples/commission/prediction.json
```

The model selected `021` after the eight-pitch reading. The [independent PEFT check](../reports/reader-commission.json) also ranked it first. Their conditional probabilities were 59.87% and 60.24%. The edit brings the shafts 0.4 Å closer and shifts the follower axially by +1.5 Å. Both runs used 73,560 sites and 122,783 bonds with both rotors relieved. Neither trial changed the −540 pN nm input torque.

| Mac replay over 14.4 ns | Unchanged `111` | Selected `021` |
| --- | ---: | ---: |
| Output turns | 2.755 | 2.803 |
| Second-half speed / target | 91.53% | 93.24% |
| Peak support force | 4.28 nN | 4.08 nN |
| Work delivered to the load | 111.60 eV | 114.81 eV |
| Share of supply delivered | 90.56% | 93.79% |
| Work credit relative to target | 87.83% | 90.36% |

Both passed. The difference is for one installation already in the test panel. Count it once when averaging over the 64 requests. The work credit shown by the command is one component of the policy utility.
