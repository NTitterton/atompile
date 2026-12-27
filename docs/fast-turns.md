# Can a cheap simulation help the designer?

The [contact comparison](contact-fields.md) gives each policy a summary of the forces in 60 numbers. A force at a prescribed angle gives little indication of how the shaft will accelerate. Can we use the same space to describe a rough simulation instead, and learn from the places where that rough model gets the physics wrong?

The [plan](../configs/fast-turns.json) fixes the experiment before seeing the new Full Turns test grades. This is a **separate screening budget**. A player can consult four approximate runs for each of the 75 choices. All players use one printed initial reading. The final decision still earns credit only on the [direct atom-by-atom tests](full-turns.md). None of the approximate runs counts as additional evidence of successful operation.

## Estimate a turn from stationary poses

Use the original [AtomPile static scan](data.md) across ten gear pairs. Every mounting has 12 input angles per tooth and 49 relative phase errors from −0.36 to +0.36 tooth. Calculate the following from all eight atomic interaction channels at the grid points.

Let `q` be the input angle in teeth and `e` the tracking error in teeth. With angular tooth pitches `a` and `b` in radians, the input angle is `a q` and the output displacement from its nominal origin is `b (e − q)`. Use a periodic cubic Hermite interpolation of the energy `U`. The partial derivatives at each node are `∂U/∂q = b τout − a τin` and `∂U/∂e = −b τout`. Average the two finite difference estimates of the mixed derivative. Derive both torques from the interpolated energy. Use the transverse force implied by torque balance and interpolate the other force components and the clearance.

For the two cases with mounting offsets, blend neighboring fields linearly in axis separation and axial offset. Clamp to the grid edges, which can affect the six-tooth pinions. Keep the reference interaction diameters in the energy and force calculation. Adjust the estimated minimum clearance ratio for the requested diameter change. Neither approximation accounts fully for a sudden close contact.

Seat the gears at the lowest connected admissible energy under the initial load, then integrate the follower with viscous resistance using 512 steps per pitch. Reverse starts begin at rest. Stop at a clearance below 0.62 contact diameters or at the edge of the phase scan. The full-turn credit gate on peak phase is 0.30 tooth, inside the range of the scan.

Each mounting needs four signed loads and five possible runs per load. The nominal trial has two possible pitch periods and the other three cases always use 36 ps per tooth. The 7,590 mountings thus need 151,800 approximations for the entire study. The original 2.48 GB scan is an upfront cost. This method needs a new scan for a new pair of gears.

## What is being compared?

- **Interpolated** chooses the largest estimated mean delivery, giving failed trials zero. Ties go to the first code in menu order.
- **Fast** receives 15 numbers for each stress in the order nominal, near, far and reverse. The 60 numbers replace the static features in the [contact network](contact-fields.md). Training targets come from the direct simulations.
- **Fast with GPT-OSS** adds the same frozen prompt state used by the earlier field model. The policy still has a shared output layer applied to each candidate position.

Keep the same physical coordinates, optimizer, three seeds, supervised examples and self-play opponents as in the corresponding contact experiment. Also train the direct-reward control. Freeze the final decisions before inspecting the new test grades. No choice depends on a direct test of a proposed mounting.

The primary estimate compares **Fast with GPT-OSS after self-play** to **GPT-OSS with static contacts after self-play**. Report the paired difference in mean delivery counting failures as zero. Use the 336 reserved prompts, paired resampling within the original 24 cells and the same 8,192 draws as [Full Turns](full-turns.md#what-remains-reserved). Report all 960 prompts separately. Keep the more restrictive seven-option study separate.

Also measure the approximation on **every** available position. A false pass can cause the model to choose a design that fails. A false rejection can throw away the only viable design. Give both counts for each pair and each stress and separate the delivery error among common passes. The 288,000 test grades include repeated physical trajectories under different prompts and limits.

## Try an estimate

From a checkout with the core package installed, run the following. The first three commands need no compiler, GPU or further download. The last one builds a direct simulator with a C11 compiler. Use a new directory for the match.

```sh
nanollm turns estimate --request examples/briefs/cycle-placement.json
nanollm turns estimate --request examples/briefs/cycle-placement.json --code 212 --json
nanollm turns choose runs/estimates.json --policy interpolated
nanollm turns simulate runs/verify-quick --request examples/briefs/cycle-placement.json \
  --left interpolated --right short-contact-league --refine
```

The estimate ranks the 75 mountings on a grid. With `--json` it reports the four estimates per returned mounting, including their predicted failures and reaction peaks. Set `--top 75` for the whole menu. A zero for every placement means the approximation could find no solution. The command still returns the first code to preserve the tie rule.

On this S8–S8 example the estimate chose `212`. Its predicted delivery was 22.53%, entirely from a predicted reverse pass. The direct simulation rejected the nominal case for clearance and support, and all three other cases ended in collisions. The contact policy chose `111`, eighth in the approximate ranking. It passed the nominal and far cases with 92.18% and 89.42% delivery. Support failures in the other two cases left a direct mean of 45.40%. Both direct time steps gave these verdicts in the clean wheel test. This is an illustration on a familiar pair.

The [Gear Screens download](data.md#inspect-a-mounting) includes these estimates, the static observations and the gear pair assignments. The [5.43 MB table](../examples/drive/fast-turns.parquet) is an **approximation** for the six named CAD parts. It has one row per nominal mounting, signed load and operating condition. Spacing and axial offset are in Å **before** mounting errors. The five settings are `nominal_18`, `nominal_54`, `near`, `far` and `reverse`. Use [the stress specification](../configs/robust.json) to recover the corresponding offsets, effective load, pitch and interaction diameter. No support limit is applied until the request is known. Unseated trials have no physical readings. Interrupted trials have no delivery fraction. Values are rounded to six decimals. The table uses CC BY 4.0 for the derived measurements with [attribution to the CAD source](../third_party/Diamond_Machine_Parts.LICENSE).

The [builder](../reports/fast-turns.json) generated 151,800 estimated trajectories covering 531,696,554 integration steps. It clipped the spacing for 264 P6–P6 settings. The first build from local static fields took 65 seconds on a single Spark CPU and 87 seconds on the Mac. Both computers produced identical files. This excludes generating the static scans. Matching the printed requests recovered all 3,283,200 [addresses on the direct schedule](../reports/fast-inputs.json) in order. The schedule uses 147,072 of the 151,800 estimated settings.

## Did the estimates match the earlier training games?

**The largest error was rejecting workable positions.** We looked up the same five proposals per training request as in [Cycle Play](robust.md#did-complete-cycle-self-play-help). This is a diagnostic on known training data. The 96,000 trials reuse 27,724 unique physical motions. Each request still applies its own support limit.

| Pair | Direct passes | Estimated passes | False passes | False rejections | Mean absolute delivery error |
| --- | ---: | ---: | ---: | ---: | ---: |
| B8–B8 | 12,659 | 4,908 | 473 | 8,224 | 31.74 points |
| P6–P6 | 7,865 | 7,875 | 454 | 444 | 4.67 points |
| S16–S16 | 13,291 | 12,809 | 907 | 1,389 | 8.31 points |
| S8–S16 | 286 | 1 | 0 | 285 | 0.87 points |
| S8–S8 | 10,815 | 4,633 | 545 | 6,727 | 25.74 points |
| **All** | **44,916** | **30,226** | **2,379** | **17,069** | **14.27 points** |

Each pair contributes 19,200 trials. The low error on S8–S16 illustrates how easy it is to look accurate on a problem with very few successes. The screen missed 285 of 286 real passes there. Across all 27,847 shared successes the mean absolute delivery error was only 3.06 points. The [error report](../reports/fast-cycle-play.json) separates disagreements about passing from errors in work measured on shared successes.

Ranking the five proposals by estimated delivery improved actual mean delivery from **33.95%** for the first proposal to **36.18%**. The number of requests passing all four cases rose from 1,136 to 1,229 of 4,800. Choosing retrospectively by the direct results could have reached 41.02% mean delivery. These figures use the original rank to break ties inside the five proposals. The full menu uses code order.

### Why were the estimates too pessimistic?

Two [diagnostic checks](../reports/fast-reactions.json) separate step size from the force estimate. These checks use only training cases and leave the registered screen unchanged.

1. Halving the time step changed 3,870 of the 96,000 decisions. False rejections fell only from 17,069 to 16,827. False passes rose from 2,379 to 2,429.
2. For every seated estimate, save the two shaft angles at the largest predicted reaction. Restore both CAD rotors and compute their forces directly at that pose, using the requested offsets and contact diameters. This required 27,704 contact evaluations. On 15,040 direct passes the estimate finished but exceeded the support limit. In 9,968 of these the support limit was the only predicted failure. At those 15,040 reported peaks, the median estimated reaction was **23.28 nN**. The median direct reading at those same angles was **4.98 nN**. In **12,594** cases the direct reading was within the limit.

On B8–B8, support alone accounted for 4,539 false rejections. The median predicted force on the 7,061 incorrectly rejected support cases was 25.77 nN, compared with 4.74 nN from the atom positions. On S8–S8, those medians were 24.49 and 4.64 nN. The discrepancy is present even for nominal trials with no diameter or mounting change. These readings identify substantial error in the approximation at the selected pose. The true peak can occur at a different time, and the approximate and direct trajectories can follow different paths. Checking a single point cannot certify a pass.

## Reproduce the estimates

Use the [static table download](contact-fields.md#rebuild-from-the-raw-fields-or-cad) and a C11 compiler. From the repository root, the first command below compiles the interpolation code in a temporary directory. All checks with `--verify` compare against the published tables. The last command needs the original contact kernel built with `sh scripts/build-contacts.sh`.

```sh
python scripts/fast_tables.py --snapshot artifacts/tables/atompile --verify
python scripts/download_experiments.py cycle-play
python scripts/fast_errors.py --verify
python scripts/fast_reactions.py --snapshot artifacts/tables/atompile --verify
```

With the cached full set of questions, `python scripts/fast_inputs.py` checks the schedule and reconstructs the analytical choices without opening outcome files. The [kernel tests](../tests/test_fast_turn.py) also check both energy derivatives, the periodic seam, the direction of work, and convergence on a harmonic potential whose transmitted work is known.

## Did the approximations help the policy?

With GPT-OSS and physical positions held fixed, supplying **estimated motion in place of static contacts** improved delivery from 19.38% to 20.87% after league training. The [paired gain](../reports/fast-evaluation.json) on 336 reserved requests was **1.49 percentage points**, with a 90% interval of +0.92 to +2.08. Weighting cells equally yielded +1.66. Complete coverage rose by five requests, gaining ten and losing five. The interval for the coverage difference includes zero.

| Decision rule | Delivery / 336 | All four / 336 | Delivery / 960 | All four / 960 |
| --- | ---: | ---: | ---: | ---: |
| Largest estimated mean | 20.29% | 75 | 19.44% | 204 |
| GPT-OSS and contacts, league | 19.38% | 67 | 18.69% | 183 |
| GPT-OSS and estimates, supervised | 21.00% | 75 | 20.02% | 199 |
| GPT-OSS and estimates, direct reward | 20.88% | 79 | 19.81% | 197 |
| GPT-OSS and estimates, league | 20.87% | 72 | 19.69% | 192 |
| Estimates and coordinates, supervised | 20.78% | 77 | 19.94% | 203 |
| Estimates and coordinates, direct reward | 20.90% | 76 | 19.84% | 197 |
| Estimates and coordinates, league | 20.27% | 67 | 19.49% | 187 |

The estimated-motion league with GPT-OSS gained 40 individual passes and lost 15 against the static contact version. On 381 common passes delivery rose from 66.08% to 68.17%. Against the motion league without GPT-OSS it gained 0.60 points of mean delivery, interval +0.20 to +1.03. Against its own supervision and direct reward it scored −0.13 and −0.01 points, respectively. Both intervals include zero. The three individual league runs with GPT-OSS scored 20.86%, 20.66% and 20.55%. The different objectives make the ranking matter. Direct reward with GPT-OSS passed 79 requests in the smaller panel, while simply maximizing the estimated mean passed the most in the larger panel. The 336 are part of the 960.

### Try the language and motion model

The three `motion.*` players are trained selectors on the frozen GPT-OSS-120B representation, physical positions and interpolated measurements. Each selector compares the 75 positions using shared weights. The model's output is a preference over the 75 available moves. There is no language vocabulary probability for these selectors. Use `full.league` to compare with the language output adapter.

```sh
nanollm turns replay --policy motion.sft --index 10
nanollm turns replay --policy motion.league --index 10 --seed 617
nanollm turns replay --policy motion.direct --index 10 --out motion.json
nanollm turns replay --policy full.league --index 10 --out league.json
nanollm turns score motion.json --against league.json --trials outcomes.csv
```

The first four commands read saved states and never open the complete-cycle grades. With no seed they average probabilities across the three fits. Each `--out` file gives all 960 moves, including the request shown in the terminal. The last command opens the grades. To access the selector in Python, pass the exact prompt and its final hidden vector as returned by the Full Turns snapshot.

```python
from nanollm.gears import motion_language, turn_exam, turn_head

rows = turn_exam.questions()
states = turn_head.states_for(rows)
policy = motion_language.load("motion.direct")
probs = policy.predict([r["prompt"] for r in rows], hidden=states["hidden"])
print(probs.shape)
```

To run the physics again from the atomic coordinates, install a C11 compiler. Use a new directory for every simulation. `--refine` also halves the time step. Add `@8029` to the player name to select just that seed. Both policies receive the same original center reading, which the simulator reconstructs before accepting a saved state.

```sh
nanollm turns simulate runs/ten --index 10 --left motion.direct --right full.league --refine
nanollm turns simulate runs/fourteen --index 14 --left motion.direct --right full.league --refine
```

The two H16–S16 examples were selected after evaluation to show opposite changes in coverage. See the code, model digests, settings, motion logs, measured work and pass reasons in each `result.json`. The initial pose files include atom positions and bonds when a mounting seated. Fresh runs can take minutes on CPU and the smaller time step can change numerical outcomes.

### Did the two examples reproduce?

The [first independent run](../reports/turn-live-10.json) shows how a motion estimate can help. The [second](../reports/turn-live-14.json) shows how it can hurt. The same 16 individual verdicts held in the published data, a new macOS run with the same step and a second run with half the step. The table shows mean work delivered, giving a failed trial zero.

| Request | Player | XYZ | Passes | Published 5 fs | Mac 5 fs | Mac 2.5 fs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Motion and language | 231 | 4/4 | 87.09% | 87.09% | 87.09% |
| 10 | Language league | 100 | 3/4 | 62.17% | 62.17% | 62.18% |
| 14 | Motion and language | 121 | 2/4 | 21.24% | 21.26% | 20.82% |
| 14 | Language league | 101 | 3/4 | 34.20% | 34.20% | 34.00% |

On request 10 the language league's closer mounting breached the clearance and support limits. On request 14 both choices failed the nominal launch. The motion-assisted choice also exceeded the support limit in reverse. An initial check expecting agreement to 0.00001 in absolute mean fraction failed on `121`. The two 5 fs runs differ by 0.000233. In a rejected nominal trial at `101` the reaction peak rose from 16.38 to 33.54 nN on halving the time step. Matching the binary decision does not establish convergence of the trajectory.

### Check the numerical sensitivity

The [larger check](../configs/turn-resolution.json) includes all 112 reserved H16–S16 requests and eight policies committed before Full Turns scoring. Request 14 belongs to this set and was already inspected. Request 10 is an earlier example. Repeat the 5 fs and 2.5 fs measurements on one independent build. Use 1.25 fs on reserved positions 27 and 28 wherever present for each signed load and pitch period. Also repeat the two illustrative duels at 1.25 and 0.625 fs. These comparisons use the same positions at every step.

The [driver](../scripts/turn_resolution.py) gives a repeated setting one integration, even when two policies picked it for different prompts. Reapply each request's own support limit. Expect 1,409 runs at 5 fs, 1,409 at 2.5 fs, 272 at 1.25 fs and 16 at 0.625 fs. Use an installed checkout with compiled contact kernels and the [Full Turns download](full-turns.md#build-or-check-a-local-snapshot). The first command checks the two saved examples offline. The next two measure and check a new set of runs on the same computer.

```sh
python scripts/turn_sensitivity.py --examples
python scripts/turn_resolution.py --workers 4
python scripts/turn_resolution.py --verify
```

### How often does the verdict change?

[3,106 separate integrations](../reports/turn-resolution-runs.json.gz) took 629,277,966 steps. The estimates below are means over 112 requests times four launches per policy **on H16–S16 alone**. Delivery is credited work, with zero for failure. A complete request passed all four checks of the installation. The last column counts individual pass flags that changed between the two Mac runs, including changes that canceled in the aggregate.

| Choice rule | Published 5 fs | Repeat 5 fs | Repeat 2.5 fs | Complete at 5 → 2.5 fs | Changed / 448 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Estimates and coordinates, direct | 60.94% | 60.85% | 60.93% | 77 → 79 | 7 |
| GPT-OSS and estimates, direct | 60.90% | 60.85% | 60.69% | 80 → 77 | 7 |
| GPT-OSS and estimates, supervised | 60.21% | 60.20% | 60.26% | 77 → 78 | 7 |
| Largest estimated mean | 60.01% | 60.11% | 59.86% | 76 → 75 | 6 |
| GPT-OSS and estimates, league | 59.79% | 59.77% | 59.77% | 74 → 72 | 6 |
| v1 placement | 53.09% | 53.09% | 53.02% | 58 → 59 | 15 |
| Full Turns league | 46.45% | 46.32% | 46.06% | 47 → 45 | 23 |
| Full Turns supervised | 44.21% | 43.79% | 44.24% | 48 → 46 | 25 |

Motion estimates helped on this pair at both step sizes. The difference between the leading two policies is small, and their order by complete requests reverses. The published Full Turns results remain unchanged.

Moving from the published measurements to the new build at 5 fs changed 24 of 3,584 verdicts. Halving the step on that build changed 96. The same motion can be judged several times. Counting each distinct combination of request and motion just once gives **12 and 71 changes out of 2,024**, respectively. Support and clearance accounted for all but one of the 96 changes. Some successful launches also changed appreciably. For the motion-assisted league the largest absolute difference in credited fraction among common passes was 0.133.

At 1.25 fs, 26 of 480 verdicts changed from 2.5 fs on the matched subset, or 10 of 268 distinct request and motion pairs. The 15 requests here follow the planned positions 27 and 28. Only position 27 existed at 54 ps per pitch and +360 pN nm. The initial report script assumed a 16th request and stopped. The corrected check counts the actual positions. No trajectory was added or removed.

On request 14, the nominal launch of `101` **passed** at both 1.25 fs and 0.625 fs. Its peak reaction fell to 7.82 and then 6.70 nN, below the 8 nN limit. The result at 2.5 fs would have suggested a clear failure. Request 10 retained all eight flags across all four steps. These two selected examples illustrate the range of sensitivities. They do not estimate the frequency of changes on other machines.

[Download the per-launch CSV](../reports/turn-resolution.csv.gz) or [inspect the grouped differences](../reports/turn-resolution.json). Regrade the measurements from the checkout with the Full Turns supplement present.

```sh
python scripts/turn_resolution.py --read
python scripts/turn_sensitivity.py --verify
```

The CSV contains overlapping panels. Filter `panel` to `full` for the table, `subset` for the 15 cases or `10` or `14` for the two illustrations. Pair by request index, policy and case across steps. The `motion` column identifies the shared integration. In the JSON each step is compared to the preceding column.

### Do two agreeing passes settle the question?

**Both finer passes for `101` disappeared.** The [follow-up on the nominal launches](../reports/turn-nominal.json) halved the timestep four more times on request 14. Each row in the table gives the maximum reaction over the same 288 ps interval. A pass requires no more than 8 nN and all the other checks. The only passes are in bold.

| Step, fs | `101` peak, nN | `121` peak, nN |
| ---: | ---: | ---: |
| 5 | 16.38 | 30.47 |
| 2.5 | 33.54 | 31.22 |
| 1.25 | **7.82** | 44.43 |
| 0.625 | **6.70** | 31.41 |
| 0.3125 | 8.14 | 31.42 |
| 0.15625 | 42.69 | 31.42 |
| 0.078125 | 10.11 | 31.42 |
| 0.0390625 | 8.94 | 31.42 |

The last row uses 7,372,800 steps per mounting. For `101`, the relative error in the energy balance was below 10⁻¹². Yet by the ninth pitch its angle differed by 0.0109 teeth from the 0.625 fs run and by the eleventh the difference was 0.0597. The force peak moved from the tenth pitch to the thirteenth. Even for `121`, where the last four peaks agreed to two decimal places, the two trajectories differed by 0.104 teeth after pitch twelve. Its largest reaction happened in pitch eight, before this separation. Neither a small energy residual nor a repeatable maximum establishes agreement later in the motion.

The [original driver](../scripts/turn_nominal.py) finished six new trials and reached its five-million-step limit. The [extension](../scripts/turn_refine.py) checks all three source hashes, builds a temporary copy with only the Python and C guards raised to eight million, and requires identical metrics at 0.625 fs for both original controls. The normal installed solver is unchanged. The following commands use the original machine and compiled kernels for the first three steps. The last command regrades the saved results with the Full Turns inputs on either machine.

```sh
python scripts/turn_refine.py initial
python scripts/turn_refine.py long
python scripts/turn_refine.py assemble
python scripts/turn_refine.py verify
```

### Does the last digit of the starting angle matter?

Yes, even at a fixed step. In the [48 new launches](../reports/turn-phase.json) I changed only where the follower starts within the final interval of the seating solver. Its midpoint is the original angle. The half-width is 0.001 / 2¹⁴ teeth, about 6.10 × 10⁻⁸ teeth. The last column uses 24 further bisections of that same interval to reduce the initial torque imbalance below 0.000001 pN nm. These are checks on the numerical solution for request 14, in the nominal mounting. They do not sample a distribution of fabrication errors.

Peak reactions for `101` in nN are in order of increasing starting angle, followed by the tighter equilibrium. Bold entries passed every check.

| Step, fs | Low | Halfway to low | Original | Halfway to high | High | Tighter equilibrium |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 33.06 | 10.80 | 16.38 | 13.24 | 37.87 | 12.28 |
| 2.5 | **5.39** | 26.19 | 33.54 | 32.14 | 32.92 | 12.54 |
| 1.25 | 22.55 | **7.42** | **7.82** | 20.88 | **5.34** | 8.16 |
| 0.625 | 11.74 | **6.54** | **6.70** | 9.68 | 8.47 | 11.29 |

At 0.625 fs, tightening the starting torque balance moved the peak from 6.70 to 11.29 nN. All four steps rejected the tighter equilibrium. Every trial with `121` exceeded the limit by at least 20 nN. These two cases explain why checking the initial conditions can be as important as refining the step when a candidate is close to a decision.

The [driver](../scripts/turn_phase.py) records the residual torque, peak step and ending angle for each pitch, and checks the original controls against the earlier measurements. The final command also recomputes all twelve starting torques. It works on the second machine without rerunning the dynamics.

```sh
python scripts/turn_phase.py run --workers 4
python scripts/turn_phase.py assemble --check-contact
python scripts/turn_phase.py verify --check-contact
```

### Use one prompt on another computer

The [recorder](../scripts/record_turn_state.py) can extract a single placement question with its exact cached GPT-OSS state. The portable file contains the original brief, printed observation, hidden vector, 75 frozen logits and two values for the rest of the vocabulary. Only a model with the specified GPT-OSS revision and token mapping is compatible. An internal checksum detects accidental changes. Use a separately trusted digest to establish which file you received.

```sh
python scripts/record_turn_state.py ten.safetensors --index 10
nanollm turns replay --state ten.safetensors --policy motion.direct
nanollm turns replay --state ten.safetensors --policy full.league
nanollm turns simulate runs/recorded --state ten.safetensors --left motion.direct --right full.league
```

To capture an entirely new prompt, use a checkout with the [native Spark dependencies](training.md), pinned GPT-OSS-120B weights and an available CUDA device large enough to run the full backbone. This is the only command here that loads the transformer. It runs the center test, formats the native direct-completion prompt and records one forward pass. It neither starts nor stops an inference service. The input must match a supported gear pair, mounting grid, operating condition and printed trial format.

```sh
python scripts/record_turn_state.py custom.safetensors --request examples/briefs/cycle-placement.json
nanollm turns replay --state custom.safetensors --policy motion.league
```

The archive path and the new center measurement were checked on CPU against recorded inputs and the original model projection. The new single-prompt CUDA entry point has not been run against a live checkpoint. For a new request on a CPU alone, the mechanical policies below can operate directly on the printed features.

### Score the mechanical policies offline

```sh
nanollm turns choose estimate.json --policy interpolated
nanollm turns choose direct.json --policy full-fast-direct
nanollm turns score direct.json --against estimate.json
```

See the [live simulation](five-probes.md#try-a-new-mounting) for the same policy on a new installation. Reading a precomputed scan for inference incurs a different cost from collecting the data for a new gear pair.

## Train with estimated motion

The estimates are **inputs**. Rewards come from direct trials. The registered experiment trains only with complete cycles. For a rehearsal with short trials, use the [Machines training setup](contact-fields.md#train-from-the-public-files) with the training and Hub extras installed. Choose a fresh output directory.

```sh
python scripts/download_v1.py machines
python scripts/fit_coordinates.py runs/fast-rehearsal --variant fast
```

This fits three seeds on 4,800 supervised requests and another 4,800 for self-play. We checked a complete rehearsal on the Mac. It used 25,920,000 short trial grades, ran 1,843,200 duels in 2,400 updates and saved answers for 384 validation and 960 test prompts without reading their grades. To try the resulting policy on a request, load its weights together with the original measurements.

```python
import json
from pathlib import Path
from nanollm.gears import fast_command, fast_picker, turn_exam

run = Path("runs/fast-rehearsal")
receipt = json.loads((run / "training.json").read_text())
estimates = fast_command.grid()
player = fast_picker.FastPicker.open(
    run / "policy.safetensors", variant="fast", estimates=estimates, sha256=receipt["sha256"]
)
print(player.choose(turn_exam.questions()[42]["prompt"]).code)
```

With [Full Turns](full-turns.md), pass the snapshot directory as `--dataset`, its trusted manifest digest as `--sha256` and use `--feedback full`. Use `--variant fast_gpt` for the model that also reads frozen states. The `--objective` flag selects `sft` for supervision alone, `direct` for reward maximization after supervision, or `league` for self-play after supervision.

The full research workflow uses a separate working cache. After preparing training grades, `python scripts/fast_fit.py` fits both variants and `python scripts/fast_fit.py --verify` checks all 18 checkpoints. Once the static contact choices are frozen, `python scripts/fast_choices.py` checks that the portable players match training, then records the six ensembles, 18 individual players and analytical control. Keep `python scripts/fast_results.py` for the final comparison after locking every test decision.

## Can stationary scans supply the training rewards?

The earlier experiment shows players estimated motion **as input** and pays them according to full direct simulations. A different use for the scan is to **pay both players using the estimates**. This would remove the need to integrate the 75,897 distinct training motions when fitting a new policy from the scan. The stationary measurements, the initial trial in each request and the GPT-OSS forward passes still have costs. The final examination still uses direct simulations.

### Why change the interpolation?

In the training games, nearby poses sometimes gave vastly different contact energies. Interpolating that raw surface produced false force peaks. We tried compressing forces alone, transforming the energy with the inverse hyperbolic sine, taking the logarithm of energy above a reference level and approximating distance with an inverse twelfth power. We also tried using the measured forces to interpolate between mountings. These explorations used the 96,000 [Cycle Play training grades](robust.md#can-gpt-oss-learn-from-the-consequences-of-full-turns).

| Training pilot | False passes | False rejections | Mean absolute error in delivery | Actual delivery when picking one of five |
| --- | ---: | ---: | ---: | ---: |
| Original scan | 2,379 | 17,069 | 14.27 points | 36.18% |
| Log energy, linear translation | 5,868 | 2,654 | 6.82 points | 37.22% |
| Log energy, translation from force derivatives | 4,059 | 4,518 | 6.54 points | 37.31% |

These were exploratory choices on the same training games. The second and third rows transform the published samples in double precision. The last approach had the smallest mean absolute error among the translation variants examined. It still made more false passes than the original. Only a comparison on other gear pairs can measure transfer.

### What changes in the mechanics?

For each pair and indexing angle, subtract a reference 0.5 eV below the lowest energy recorded anywhere on that scan. Take the natural logarithm of this positive difference in eV. Divide the force and torque channels by the same energy difference. Interpolate in those coordinates. To return to physical units, exponentiate, add the reference back to the energy and multiply the force and torque channels by the exponential.

The two off-grid stress cases shift the shaft spacing and axial position. Moving a shaft changes the energy at a rate given by the negative force along that axis. Use these measurements as the two end slopes of a cubic along each edge of the enclosing cell. Start with bilinear interpolation and add the difference between each edge cubic and its chord, weighted linearly across the cell. This recovers a single cubic on a cell edge and respects both measured slopes at every corner. Take analytic translation derivatives of that surface. Estimate the angular derivatives of the correction by differencing neighboring samples, then use the same angular interpolation and stepping rule as before.

### How to compare training rewards

The [registered comparison](../configs/scan-rewards.json) uses the [same GPT-OSS-120B policy](full-turns.md#which-part-of-training-benefits-from-longer-runs) for both sets of approximate rewards. Fit three seeds with supervision, then continue each in self-play with the same approximation. At deployment, give the network only its printed request. Separately, let an analytical player consult all 300 estimates at prediction time and maximize their mean delivery.

The primary comparison is the difference in direct mean delivery between the two self-play ensembles on the 336 reserved prompts. Keep the original paired resampling procedure, including the zero for every failure. Also report each starting model, the original short and full feedback policies, the analytical players and the comparison on all 960 prompts. These experiments cannot change the main checkpoint selection.

### Did the forecasts reproduce?

The first independent builds differed in 5,616 of the 151,800 approximate trajectories. Of the 96,000 earlier training comparisons, six pass flags and five choices among 4,800 sets of proposals changed. Tiny differences in the logarithm and exponential can grow during integration. Keep this sensitivity in mind when interpreting a rounded result.

The [portable calculation](../scripts/log_surface.py) uses the same order of operations for the logarithm and exponential on both processors. It range-reduces inputs by powers of two, then evaluates short power series in double precision. The [numerical tests](../tests/test_log_surface.py) compare the functions at 20,001 arguments, check agreement with the untransformed measurements at grid points, and differentiate the reconstructed energy independently to check both torques. Both processors produced the same [5.06 MB file](../examples/drive/log-turns.parquet) over [590,405,934 steps](../reports/log-turns.json). Rebuilding the table from the original static fields on one Spark CPU took 152 seconds. This checks reproducibility. Validation still requires the direct simulations.

Only this version supplied rewards. It made [4,077 false passes and 4,515 false rejections](../reports/log-cycle-play.json) in the 96,000 training comparisons. The average absolute delivery error was 6.55 points. Ranking five proposals raised the realized mean from the original estimate's 36.18% to **37.33%**. The number passing all four cases rose from 1,229 to **1,299**. The same games informed the design of this approximation.

### Inspect a case where the support load matters

```sh
nanollm turns estimate --request examples/briefs/cycle-placement.json --method log-energy
nanollm turns choose runs/log.json --policy log-energy
nanollm turns simulate runs/log-example --left log-energy --right interpolated \
  --request examples/briefs/cycle-placement.json --refine
```

On the same S8–S8 example, the logarithmic method chose `131` and predicted four passes with 87.75% delivery. The [direct run](../reports/scan-example.json) passed three and delivered **66.49%** counting the failure as zero. Bringing the two gears closer raised the support reaction to 6.158 nN against a 6 nN limit. The screen predicted only 4.815 nN. Both 5 fs and 2.5 fs tests rejected that case. The original interpolation chose `212` and passed none. Both choices here come from ranking estimates directly. No trained policy participated.

### Reproduce the two training runs

Use the [full-turn prompt states](full-turns.md#build-or-check-a-local-snapshot), the two small tables included with the code, and the training extra. The [training script](../scripts/scan_fit.py) reads only the prompts and states from Full Turns. It recomputes the payoffs from each local table. The optimizer, initialization and three seeds come from the original experiment. Supply a fresh directory for each fit.

```sh
python scripts/scan_fit.py runs/scan-fits --dataset artifacts/experiments/full-turns --sha256 "$TURN_SHA"
python scripts/scan_fit.py runs/scan-fits --dataset artifacts/experiments/full-turns --sha256 "$TURN_SHA" --verify
```

With the original research cache at `runs/full-inputs`, omit the dataset and digest. The two optional checks below also need the [static field shards](contact-fields.md#rebuild-from-the-raw-fields-or-cad) and [Cycle Play](data.md#learn-from-the-five-proposals), respectively.

```sh
python scripts/log_surface.py --verify
python scripts/scan_results.py --training
```

Across the [twelve checkpoints](../reports/scan-fit.json), the fits used 4,800 optimizer updates and 3,686,400 duels. Replaying the saved weights recovered all [24,192 choices](../reports/scan-choices.csv.gz) on both hosts. There are 384 validation prompts, 960 test prompts and 18 decision rules including individual seeds, ensembles and analytical controls. The two self-play ensembles agreed on just 507 of 960 test prompts. Both favored code `101`. It was chosen 454 times with original scan feedback and 685 times with the transformed feedback. The direct grades will determine whether the different proposals help.

## Do more accurate estimates teach a better output adapter?

The [held-out comparison](../reports/scan-results.json) showed little difference. Training the GPT-OSS league on the log energy approximation yielded 15.02% delivery on the 336 reserved requests and 40 complete passes. Training on the original linear approximation gave 15.10% and 41. The difference was −0.08 points with a 90% interval of −0.41 to +0.27. On all 960 the corresponding numbers were 14.57% with 112 and 14.46% with 118. The measured full-cycle league scored 15.58% and the short league 16.45% on the smaller panel.

Consulting the scan at prediction time made a larger difference. Choosing the best estimated mean gave 20.38% and 72 complete passes for log energy, versus 20.29% and 75 for linear interpolation on 336. The approximations have two different uses here. A GPT-OSS output adapter trained on their rewards only sees the prompt when making a proposal. A search using the scan has all 300 estimates in front of it.

### Where did the approximations go wrong?

Each table entry is **false passes / false rejections** out of 24,000 grades for that mesh and condition. A false pass means a simulation accepted by the approximation and rejected by the direct solver. Both apply the same grading limits.

| Pair and estimate | Nominal | Near | Far | Reverse |
| --- | ---: | ---: | ---: | ---: |
| H16–S16 linear | 669 / 1,406 | 1,056 / 3,313 | 1,259 / 3,123 | 1,210 / 3,210 |
| H16–S16 log | 722 / 834 | 1,017 / 3,400 | 1,251 / 2,927 | 1,804 / 2,091 |
| S16–S32 linear | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| S16–S32 log | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| S8–H16 linear | 6 / 871 | 6 / 107 | 4 / 180 | 11 / 88 |
| S8–H16 log | 213 / 761 | 30 / 105 | 67 / 158 | 65 / 86 |

Across 288,000 grades the log method cut false rejections from 12,298 to 10,362 and increased false passes from 4,221 to 5,169. Mean absolute error in credited delivery fell from 3.39 to 3.11 points. On the separate sets of shared passes, the average bias changed from +0.44 to −0.74 points. On S16–S32 the two methods agreed with the direct solver because all three rejected every placement. This tells us little about their ability to rank workable designs there.
