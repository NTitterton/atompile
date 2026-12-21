# Can the 120B designer fix its own mistakes?

The placement model ranks a grid in one forward pass. Its five highest choices can fail in similar ways. The [beam experiment](motion.md#a-mounted-example-from-moores-archive) is one such example. A [small editor](motion.md#five-calls-on-held-out-machines) already uses simulation feedback. This follow-up trains a large model to revise proposals itself.

This is a new [experiment](../configs/revision.json) motivated by the first held-out results. Use the already selected placement model and the original 75 choices on moving gears. Keep both earlier model selections frozen. Fit a separate GPT-OSS-120B adapter for the next move after one to four measurements.

## What the designer sees

Every request retains the nominal observation and the grid definition. At each call the simulator returns the robust utility, nominal utility, how many of the 36 stresses passed and information about the worst case. Only previously tried moves can appear in the history. Disallow repetitions. The best measured utility wins, with the earliest attempt breaking ties. The simulator still evaluates every attempted design. Omitting feedback hides the measurements from the model while keeping the same constraints and remaining actions.

## Training

1. Use 4,800 training briefs on five training meshes. Produce a state after each of the first four moves. Half the histories in expectation follow the placement model's ranking. A quarter retain its opening and sample the remaining moves uniformly without replacement. The rest are uniform. Hide scores on 20% of source requests by a deterministic draw. For each next move the supervised target is the best untried program by the original short-screen robust utility.
2. Select the supervised epoch on the 384 original validation requests. Their histories use the frozen placement ranking, always with feedback. Score one proposed move per history, averaging the best resulting utility over the four lengths and the two validation meshes. Include the initial checkpoint.
3. On a separate 480 league requests per training mesh use the parent opening. Generate the remaining histories by sampling the chosen supervised model, with the same feedback dropout rate. Save these histories before starting policy updates. At every state compare independent proposals from the current policy and a current or historical rival. Reward the difference between their **best utilities after the move**, using the original signed margin reward. A pair of moves that both fail to improve on the incumbent ties. The histories stay fixed during the league. Self-play trains one-step revisions. The final test rolls out the whole sequence.
4. Use the same validation measure to lock the best supervised and best updated league epochs. Recommend the higher score before generating new test prompts. Use the original four adapted layers and sparse language head. The model never sees untried utilities in its prompt.

### Which model advanced?

The [validation decision](../reports/revision-fit/locked.json) selected self-play epoch four by mean best utility after one more move. The frozen parent scored −0.2651 on these histories. Negative utility is possible on a failed stress case. Each validation request contributes four histories, so the 1,536 decisions share 384 requests.

| Stage | Tokens over four epochs | Updates | Duels | Histories improved | Mean best utility |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Supervision](../reports/revision-fit/sft.json) | 29,271,560 | 783 | 0 | 497 / 1,536 | −0.2537 |
| [Self-play](../reports/revision-fit/rl.json) | 14,632,244 | 389 | 614,400 | 538 / 1,536 | −0.2463 |

Both stages updated 2,904,192 parameters. Replaying the cached transformer inputs before adaptation gave zero maximum relative error on 991 supervised batches and 1,449 batches at league initialization. The 9,600 league histories came from 2,400 drive requests. The model drew new moves against current and historical opponents at those states. Its own choices can create different histories during a five-call test.

## Test design

Use the three previous held-out mesh families, four signed loads and two speeds. Within each of the 24 cells draw 24 unused physical grids. Disallow matching the original 960 test requests even if only support and objective have changed. Rotate through the Cartesian product of eight support limits and three priorities. This gives 576 new requests. They reuse the underlying physical tables and meshes of the original test. Treat this as a follow-up on new combinations within those meshes.

The primary comparison is final short-screen utility of the recommended policy versus the original top five. Every language revision arm opens with the same placement-model action. The next four calls use each arm's own previous results. Compare supervised, league, the recommended adapter without feedback, and the small editor with and without that fixed opening. Report a one-call baseline and the best result from the full 75-action grid. Resample matched requests within each cell 4,096 times and report the 5th and 95th percentiles. Use the early return of a feasible program as an additional metric. Separate changed attempts from changed final designs.

Reserve three requests per cell by question hash before scoring. Repeat the final selections under the [complete-cycle tests](motion.md#complete-cycles-on-held-out-meshes). The longer trials can disagree with the 36-condition short screen. No result from them can change the selected weights.

## Five calls on new requests

The [short test](../reports/revision.json) gave the selected reviser **+0.0101 mean utility** over trying the placement model’s top five proposals. The paired 5th–95th percentiles were +0.0018 to +0.0185. Both returned 103 robust placements. The reviser gained five and lost five. It improved utility on 240 requests, tied on 130 and lost on 206.

| Proposal rule | Calls | Mean best utility | Nominal passes | Passed all 36 stresses |
| --- | ---: | ---: | ---: | ---: |
| Placement model’s first choice | 1 | −0.3375 | 262 | 91 |
| Placement model’s top five | 5 | −0.2129 | 407 | 103 |
| Small editor with its own opening | 5 | −0.2037 | 410 | 92 |
| Placement opening, then small editor | 5 | **−0.1973** | 407 | 101 |
| Supervised 120B reviser | 5 | −0.2034 | 403 | 105 |
| Selected 120B reviser | 5 | −0.2028 | 408 | 103 |
| Selected reviser with readings hidden | 5 | −0.2033 | 408 | **106** |
| Exhaustive grid reference | 75 | −0.0916 | 550 | 123 |

Each row covers 576 requests. Of the 103 passes returned by the selected reviser, 91 came on the first call, seven on the second, none on the third, three on the fourth and two on the fifth. All 123 solvable requests were H16–S16. **73% of the utility increase** over the original ranking came from S16–S32, where no placement passed the full short screen. That family improved from −0.5005 to −0.4784.

The readings changed the sequence on 574 requests and the returned design on 242. Their estimated contribution to utility was +0.0005 with a paired interval of −0.0049 to +0.0059. The comparable difference from supervision was +0.0006, with an interval of −0.0045 to +0.0056. The data do not establish that showing feedback or adding self-play helped this reviser at the five-call budget. For a resource-limited rerun, retain the [small editor](motion.md#a-five-call-editor) as a baseline.

## What survived complete rotations?

The ranking changed when the gears had to turn for longer. On the [72 reserved requests](../reports/revision-cycles.json), the original top five passed 79 of 288 conditions. The selected reviser passed 71. It gained three passes at nominal settings but lost eleven across the two mounting errors and the cold reversal. The highest mean delivery here came from the small editor choosing its own opening.

| Policy | Passed all 36 short stresses, of 72 | Full-cycle passes, of 288 | Passed all four long cases, of 72 | Mean delivery with failures at zero |
| --- | ---: | ---: | ---: | ---: |
| Opening | 13 | 78 | 11 | 16.02% |
| Placement model’s top five | 14 | 79 | 11 | 16.76% |
| Small editor | 12 | **82** | **13** | **18.69%** |
| Placement opening, then small editor | 13 | 81 | **13** | 17.67% |
| Supervised 120B reviser | 13 | 76 | 10 | 16.73% |
| Selected 120B reviser | 13 | 71 | 9 | 15.32% |
| Readings hidden | 14 | 71 | 7 | 15.11% |
| Best of 75 on the short screen | **16** | 69 | 9 | 15.03% |

The primary paired difference in delivery for revision minus ranking was **−1.44 percentage points**. The 5th and 95th percentiles were −2.875 and −0.001 points, close to zero at the upper end. Delivery improved on nine requests, tied on 51 and fell on 12. Relative to the small editor the difference was −3.37 points, interval −4.98 to −1.82. Resampling kept all four outcomes for each request together.

The 322 distinct selected mounts required 1,386 simulations and 109,261,882 integration steps. All 98 nominal rechecks at half the step agreed on pass or fail. Shared mounts count once in this simulation total. A policy that tries all 75 short options still selects its winner *before* seeing any long test.

### Trace the disagreement

Only six of the selected reviser’s 13 robust short-screen winners passed all four longer tests. Three more passed the long tests despite failing at least one short stress. The two tests change both duration and perturbations. Extending the horizon alone would require holding the perturbations fixed.

```python
from collections import Counter, defaultdict
from pathlib import Path
from pyarrow.parquet import ParquetFile

base = Path("artifacts/snapshots/v1/atompile/data")
decisions = ParquetFile(base / "revision_decisions/test/policies.parquet").read().to_pylist()
trials = ParquetFile(base / "revision_cycles/test/cycles.parquet").read().to_pylist()
outcome = defaultdict(dict)
for row in trials:
    outcome[row["id"], row["action"]][row["case"]] = row["admissible"]
changes = Counter()
for row in decisions:
    key = (row["id"], row["move"])
    if row["policy"] == "self_play" and key in outcome:
        long_pass = all(outcome[key][k] for k in ("nominal", "near", "far", "reverse"))
        changes[row["short_all_pass"], long_pass] += 1
assert sum(changes.values()) == 72
print(changes)
```

The two keys in each tuple indicate success on the short screen and on the longer panel, respectively. The 98 additional step checks stay out of the four-case verdict.

## Run the study

Use the Spark training environment and [placement checkpoints](training.md#execution). Keep the original outputs in `runs/continuation`. The workflow writes its own recipes, samples and adapters under `runs/revision` and `artifacts/models/nanollm-revision`. Each process loads at most one backbone.

```sh
python scripts/revision_model.py parents
python scripts/revision_model.py cache
python scripts/revision_model.py sft
python scripts/revision_model.py histories
python scripts/revision_model.py rl
python scripts/revision_model.py test
python scripts/revision_model.py verify
python scripts/revision_cycles.py --workers 6
python scripts/revision_cycles.py --verify --export artifacts/atompile/revisions
```

The first step uses the frozen placement caches for training, validation and play. `histories` runs the selected supervised adapter one step at a time. Independent reproducible draws from the legal moves are keyed to the prompt hash. The sampler saves the chosen interval of the cumulative distribution and the uniform variate. Before caching another step, the runner zeros all attention corrections, then checks that the last four layers reproduce each unadapted reference state. It restores the supervised weights before the next sample. The league trains on all 9,600 states with the full grammar minus moves already played.

The test runner accepts only prompts and legal menus for each revision. It checks the lock, the input hash and every preceding proposed move before reusing a batch. The complete-cycle runner accepts only the selection made on the short screens. Its `--partition START STOP --plan-sha256 SHA` mode can split the work by request between CPU hosts. Assemble the completed records under `runs/revision-cycles/runs` and use `--combine`. Each request's policies must share one simulator build.

For an exact replay of the stored cycle report, use the training host’s Python 3.12. Recomputing on macOS with Python 3.11 changed 26 aggregate delivery ratios by at most 1.67 × 10⁻¹⁶. Every pass flag and paired contrast was identical. The unmodified report passed an exact comparison on both machines under Python 3.12. The exported tables and recorded designs are also readable with Python 3.11.

## Try one installation

Use a drive brief with the matching moving tables available. A known opening provides the first measurement. Alternatively, supply the placement model as `--parent`. The reader replaces the adapters in memory and shares the same base weights.

```sh
nanollm revise configs/beam.json artifacts/revise \
  --opening 302 --adapter artifacts/snapshots/v1/nanollm-revision
nanollm revise configs/beam.json artifacts/revise-model \
  --parent artifacts/snapshots/v1/nanollm --adapter artifacts/snapshots/v1/nanollm-revision \
  --record-to artifacts/recorded-calls
nanollm revise configs/beam.json artifacts/revise-cpu --recorded artifacts/recorded-calls
```

The last command uses only CPU measurements and the recorded token distributions. Every recorded prompt must match the complete history of previous attempts, including the measured values. `design.json` records all calls and the best installation, `feedback.json` lists the individual measurements and `design.xyz` contains the seated geometry when initialization succeeds. Use `--blind` to hide measurements, with fresh predictions or their own matching recordings.

AtomPile splits the follow-up into `drive_revisions` for supervised next-move examples, `revision_requests` for source briefs in the test, `revision_decisions` for actions actually taken and `revision_cycles` for extended trajectories. The original training, league and validation sources are in `design`. Group by parent brief before sampling. All four history lengths belong together.

### Replay the measured S8–S16 example

With the original moving tables and CAD in place, try the [five recorded calls](../examples/revisions/beam) without loading either model.

```sh
nanollm revise configs/beam.json artifacts/feedback --recorded examples/revisions/beam
```

| Call | Code | Center distance in Å | Axial offset in Å | Nominal utility | Robust utility | Passed out of 36 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `302` | 79.75 | −4 | −0.163 | −0.541 | 15 |
| 2 | `421` | 80.25 | 0 | −0.344 | −0.625 | 4 |
| 3 | `441` | 80.25 | +4 | +0.642 | **−0.302** | 15 |
| 4 | `432` | 80.25 | +2 | −0.271 | −0.549 | 10 |
| 5 | `321` | 79.75 | 0 | +0.543 | −0.379 | 9 |

The first call used the placement adapter. The next four used the selected reviser with every prior measurement visible. It kept call three. The nominal motion worked, but the worst case was a collision. The opening and final selection passed the same number of stresses. The returned geometry is a 15,824-atom **failed robustness test**. Use it to see how partial credit changes a ranking. The Spark’s live prediction and CPU replays on both machines gave byte-identical `design.xyz`, `feedback.json` and `design.json` files.

This example shares a training mesh. The [576 fresh requests](#five-calls-on-new-requests) use different pairs.

### Check the adapter from a portable copy

The [PEFT comparison](../reports/reader-revision.json) used the first revision after opening with `302`. Both readers chose `421` on the 370-token prompt. The last hidden vectors matched exactly. Total variation was 0.0170 over the 74 remaining choices. The next three ranks changed order at BF16 output precision.

With the [Machines edition](data.md#build-atompile-machines) and the placement and revision adapter snapshots, the following reproduces the three placement examples and this five-call run in an isolated workspace. It checks the recordings against the weights and writes each set of measurements under `artifacts/check-mounts`. No base weights or internet connection are required.

```sh
python scripts/replay_examples.py artifacts/check-mounts \
    --dataset artifacts/snapshots/v1/machines --studies placement revision
```

## When to edit the teeth

The previous [fixed-installation comparison](synthesis.md#measured-edits-at-fixed-mounts) found a benefit from screening model proposals. Many requests did just as well when the model had seen a different request for the same two parts. Can an engineer still benefit from trying those edits *after* using measured feedback to choose where to put the gears?

This [follow-up](../configs/integrated.json) uses all 72 full-cycle requests reserved for the revision study. We fixed it during supervised training, before any revision test prompts or predictions. The requests are fresh within the same three held-out mesh families. The comparison shares data with the revision test and cannot establish performance on further gear families.

1. Take the opening and the four moves from the recommended revision policy. Choose the first mount with the highest robust short-screen utility. Its two-pitch result at nominal conditions becomes the input measurement for the frozen assembly model. The model never receives a complete-cycle result.
2. Retain the uncut incumbent and try three **additional** possibilities. The integrated approach takes the three most likely nonzero combinations of driver and follower edits. Reassignment takes those three from another request for the same ordered mesh. Uniform editing samples three different nonzero combinations. The remaining control picks three previously untried uncut mountings uniformly. Each approach spends eight short-screen calls per request. The unmodified five-call result is a separate reference.
3. Test the first maximum of the same robust utility on four full-cycle disturbances, with the original subset for half-step checks. Count an unseated drive as a failure. Do not replace a failed winner with another proposal.
4. Compare the mean delivered fraction, zero on failure, for the integrated model versus uniform editing. Use the original paired bootstrap, resampling whole requests within mesh, signed load and speed. Report the other contrasts, pass counts and work on common successes separately. Extra measurements used to verify an already observed incumbent provide no new information to either player.

The placement and revision models use the drive grid. The assembly model uses the two edit fields at its selected location. These are three adapters on the same GPT-OSS-120B backbone. The support limit can reach 24 nN in the drive questions, higher than in assembly training.

### What three extra calls bought

The [complete-cycle comparison](../reports/integrated.json) favors using the last three calls for tooth edits. The placement and revision models already chose five possible mountings. The assembly adapter proposed changes at the best of those five. It replaced the uncut gears on 54 of 72 requests.

| Policy after the initial five | Edits kept | H16–S16 | S16–S32 | S8–H16 | All passes | All four | Delivery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stop after five | 0 | 68 | 0 | 3 | 71 | 9 | 15.32% |
| Try three unused mounts | 0 | 66 | 0 | 3 | 69 | 7 | 15.00% |
| Three random edits | 41 | 71 | 0 | 8 | 79 | 10 | 17.25% |
| Edits from a different request on the same mesh | 55 | 69 | 0 | 21 | 90 | 9 | 20.29% |
| Three edits for this request | 54 | 70 | 0 | 17 | 87 | 12 | 19.35% |

Mesh columns count passes in 96 trials each. **All passes** counts successful cases out of 288. **All four** counts requests out of 72 where every case passed. Delivery averages over all cases with failures at zero. The original five calls are the same for every row.

- The planned comparison with random edits improved delivery by **2.10 percentage points**. The 5th and 95th percentiles from 4,096 paired resamples were +0.53 and +3.78 points. There were 21 wins, 40 ties and 11 losses across requests. All eight net additional passes came from the two smaller meshes. S8–H16 gained nine while H16–S16 lost one.
- Across the 71 cases where both policies succeeded, mean delivered fraction was 66.28% for the model and 64.38% for random edits. Absolute work at the load totaled 2,166 versus 2,177 eV. The higher fraction coexists with slightly less total useful work on those matched cases.
- Relative to borrowing the same model’s edits from another request, the estimate was −0.94 points with a range of −2.40 to +0.55. The number of passes changed from 90 to 87. These trials support the usefulness of the proposals. They leave the value of tailoring the cuts to a particular operating request uncertain.
- Halving the integration step on the nominal condition changed one of 24 verdicts for the reassigned edits and none for the other policies. The evaluation recorded 30,384 short trials and 911 longer trials including the numerical checks. It used 844 distinct short and 211 distinct final designs across requests, sharing repeats among the five methods.

### From one drive brief to both rotors

Use [the H16–S16 example](../examples/engineer/brief.json) or make another grid for S8–H16, H16–S16 or S16–S32. The input has no answer or selected placement. The [engineer command](../src/nanollm/revision/pipeline.py) measures the first sensor reading and each stress directly. It needs the reference CAD and the compiled contact kernels. It works independently of the large motion tables.

```sh
nanollm engineer examples/engineer/brief.json artifacts/live --models artifacts/snapshots/v1
nanollm engineer examples/engineer/brief.json artifacts/repeated --recorded artifacts/live/recordings
nanollm view artifacts/repeated/trajectory.html artifacts/repeated/machine
```

Only the first command loads the 120B model. The six recordings cover the first mount, four revisions and a distribution over tooth edits. Scoring the three proposed edits takes three more physical trials. Each of the eight short trials runs 36 stress cases, including the nominal pair. The initial two-pitch sensor reading is shared by every competitor and is separate from the budget.

`design.json` lists each placement and the feedback available after testing it. `history.json` contains its 180 short measurements and the opening sensor reading. `request.json` is the chosen mount in [retrofit format](synthesis.md#replay-two-installed-machines). Under `machine`, inspect `pair.xyz`, `pair.mol` and `trials.json`. The first proposal in that file is the existing uncut design, followed by the three edits. The four full-cycle verdicts and the numerical sensitivity check apply only to the winner. A returned assembly may fail any of these tests.

For a recorded run, the tool recomputes the observations before using each prediction. A changed mounting, prompt, order, allowed action or reference measurement invalidates the replay. The command also rechecks the linked motion and geometry. It leaves the destination unused if an earlier stage fails.

### When the short test misses an impact

[Compare three responses to the same H16–S16 brief](../examples/retrofit/h16-s16/comparison.html). Select **Revised mount**, then **Peak force**. The support force rose sharply after the early observation ended. The first two pitches took 36 ps and reached only 2.45 nN. The nominal run first exceeded 10 nN at 83.770 ps. The closest separation crossed below 0.68 σ at 89.565 ps. At 93.995 ps the reaction peaked at **37.81 nN**. The full 288 ps run failed. Halving the time step gave 37.80 nN and the same verdict.

| Installation | Span and offset | Nominal | Near | Far | Reverse start |
| --- | --- | --- | --- | --- | --- |
| Intact at the opening mount `212` | 101.45 Å, −2 Å | Fail | Fail | Pass | Fail |
| Edit the follower at `212` | 101.45 Å, −2 Å | Pass | Pass | Fail | Pass |
| Intact at the revised mount `342` | 101.95 Å, +4 Å | Fail | Pass | Pass | Pass |

The [fixed-mount study](synthesis.md#replay-two-installed-machines) spent its eight proposals on different cuts at the opening mount. The live feedback run spent five on placements and the remaining three on edits. The two winning strategies each passed three conditions, but they failed under different loads and alignments.

On the Spark, the placement and revision adapters selected `212 200 302 202 342` in order, with 21, 26, 25, 20 and 28 passes across 36 short trials apiece. At `342` the assembly adapter proposed three cuts to the follower. Codes 60, 59 and 57 passed 22, 9 and 23 of the 36 trials. All three scored below the intact gears on robust utility. The intact installation therefore advanced to the long tests. No full-cycle outcome entered the decision.

To repeat all eight proposals on a CPU, run these commands in a checkout with the reference parts and contact kernels. This uses the [six saved predictions](../examples/engineer/recordings). Reintegrating on the Mac gave the same pass and stop decisions for all 288 short stresses, the four long conditions and the half-step repeat. Both exported coordinates and bonds were byte-identical.

```sh
nanollm engineer examples/engineer/brief.json artifacts/feedback --recorded examples/engineer/recordings
nanollm view artifacts/feedback/trajectory.html artifacts/feedback/machine --labels 'Revised mount'
```

### Reproduce the integrated comparison

Run the [revision study](#run-the-study) through decision verification first. The reference stage measures the selected mount and checks the 36 short results against the original utility and pass flags. Only `predict` needs the GPU. The later steps use the frozen choices and never update weights.

```sh
for step in reference predict screen qualify report
do
  python scripts/integrated_drives.py "$step" --workers 6 || exit 1
done
python scripts/integrated_drives.py verify --export artifacts/atompile/integrated
```

The [typed export](../cards/atompile.md#combining-placement-and-tooth-edits) includes controller assignments and all distinct short and long tests from the follow-up. It links to the earlier five placement moves by request ID. Its audit reconstructs each proposal from the recorded log probabilities, recalculates the winner without seeing the long results and checks work, step counts and support limits before recomputing the statistics.

## Does one nominal turn help choose among five?

The [cycle filter](../configs/cycle-filter.json) asks whether the full-cycle reversal arose because the reviser missed useful mounts or because its short score chose poorly among them. This is a follow-up on the same 576 short grids. No new training occurs. The first 72 complete-cycle results motivated this question.

1. Keep the original hash order within each of 24 mesh, load and speed combinations. Skip the first three requests in each cell, which were used for the earlier complete cycles. Take the next eight, giving 192 requests. Grid combinations are distinct. A specific mount or part can recur.
2. Freeze the five original proposals from each of six methods. For each list, keep the original short-score winner as a control. Then allow five additional simulations at nominal conditions, each long enough for both gears to complete a turn. Keep the highest short score among those that pass, breaking ties by first occurrence. Keep the control if none pass.
3. Seal those decisions before running the near, far and cold reversal challenges. Score every proposal on all three so the best choice with hindsight is also known. Run the [original protocol](../configs/transfer.json) at 5 fs. Repeat nominal cases for the first request in each new cell at 2.5 fs. Never use those repeats to pick a winner.
4. The primary comparison is the change in failure-adjusted delivery for the selected self-play reviser on the three hidden challenges. Average within each request first. Use 4,096 paired resamples within the 24 cells, keeping all three stresses together. Report the 5th and 95th percentiles, pass counts and all-three successes. Treat the best possible delivery among the five as a diagnostic bound.

The filter costs five extra nominal simulations. Only comparisons between filtered policies have that same extra budget. All choices for the unfiltered policies are already recorded. Measurements shared by several policies only need to run once.

### How often did a nominal run change the decision?

Across 2,597 different request and placement combinations, 506 passed the nominal cycle. Considering the union of proposals from **all six methods**, only 63 of 192 requests had even one nominal pass. The following counts refer to the selected self-play reviser's own list of five.

| Pair | Requests | Original choice passed | Some proposal passed | Choice changed |
| --- | ---: | ---: | ---: | ---: |
| S8–H16 | 64 | 3 | 7 | 4 |
| H16–S16 | 64 | 37 | 50 | 13 |
| S16–S32 | 64 | 0 | 0 | 0 |
| All | 192 | 40 | 57 | 17 |

On 135 requests the filter fell back to the original choice because all five proposals failed the nominal run. The filter could change performance on the three independent challenges for at most 17 requests. An extra turn alone cannot compensate for the absence of a passing candidate.

Halving the step from 5 to 2.5 fs changed one of 323 nominal decisions about a specific mount. The finer setting gave 60 passes in place of 59. At request 96, all six methods put code `002` first in their five proposals. That code never won their short-utility ranking. No method had a nominal pass at the original resolution. The half-step result would therefore change all six choices on this one request. The locked decisions use the original resolution.

### Did the clearance reversal converge?

**No.** The [registered installation](../reports/clearance/registration.json) is H16–S16 at 99.7 Å separation under 360 pN nm of load. We repeated this one case on two independent builds after noticing the reversal. Each run attempts the same 288 ps. The table shows the closest contact distance divided by the pair's contact length σ. Values below 0.68 fail, and a value below 0.62 stops the run as a collision.

| Step (fs) | [Mac](../reports/clearance/mac.json) | [Spark](../reports/clearance/spark.json) | Outcome |
| ---: | ---: | ---: | --- |
| 5 | 0.65342 | 0.65342 | Both fail |
| 2.5 | 0.71062 | 0.71066 | Both pass |
| 1.25 | 0.65559 | 0.65559 | Both fail |
| 0.625 | 0.72549 | 0.66894 | Mac passes, Spark fails |
| 0.3125 | 0.68131 | 0.68133 | Both pass |
| 0.15625 | 0.61999 | 0.61999 | Both stop at 269.6 ps |

At 0.625 fs the peak reactions were 5.56 and 16.12 nN respectively, both within the specified 24 nN limit. The difference in clearance changed the verdict. All 12 relative work balance errors were below 4 × 10⁻⁸. Even that accuracy in total work leaves the closest approach uncertain. Treat the installation as unreliable. This case was chosen for its disagreement and cannot estimate how often the problem occurs across designs.

To verify the saved measurements without integrating again, run the following command from the checkout. To measure independently with a new compiled build, replace the verification arguments with `--record path/to/new.json`.

```sh
python scripts/clearance_check.py --verify reports/clearance/mac.json reports/clearance/spark.json
```

### Did the extra turns improve selection?

On the three hidden challenges, filtering the self-play reviser’s choices increased mean delivery from 15.73% to 16.15%, counting any failure as zero. The [primary gain](../reports/cycle-filter.json) was **0.42 percentage points**. The 90% paired interval from −0.16 to +1.06 includes no change. Delivery improved on seven requests, fell on five and tied on 180. The extra simulations bought five additional passes out of 576 tests.

Each arrow below compares ranking by the short score alone with applying the nominal filter to **the same five proposals**. The last column uses hidden outcomes to select the highest-delivery proposal in each list. It bounds the score available from changing the selection rule alone.

| Source of proposals | Stress passes, 576 tests | All three, 192 requests | Mean delivery | Hindsight delivery |
| --- | ---: | ---: | ---: | ---: |
| Placement model’s top five | 152 → 153 | 40 → 40 | 16.21% → 16.20% | 19.45% |
| Small editor | 157 → 157 | 47 → 47 | 17.77% → 17.62% | 19.96% |
| Placement opening, then small editor | 157 → 159 | 44 → 45 | 17.15% → 17.25% | 20.23% |
| Supervised 120B reviser | 143 → 145 | 38 → 38 | 15.64% → 15.62% | 19.60% |
| Selected 120B reviser | 145 → 150 | 38 → 40 | 15.73% → 16.15% | 20.01% |
| Selected reviser with readings hidden | 147 → 153 | 39 → 40 | 16.12% → 16.37% | 20.29% |

The filtered self-play rule passed 46 near, 52 far and 52 reverse trials. All 150 passes were on **H16–S16**. For that pair it captured 40 of 52 possible three-stress successes. On S8–H16 even hindsight salvaged only one individual pass among the self-play proposals. None worked on S16–S32. At the same budget the filtered small editor led self-play by 1.47 points in delivery, with a paired 90% interval of +0.32 to +2.54. This secondary comparison is one of several controls.

### What if nominal operation must pass too?

As an additional diagnostic, require a single proposal to pass all four conditions. The nominal test now influences both selection and the outcome. The filter keeps the original choice whenever that choice passed the nominal turn, so it **cannot lose** an existing four-condition success. The selected reviser kept all 26, gained ten and still missed eight of the 44 attainable successes. The filtered small editor achieved 41 of 44. Use the separate three-stress result above to judge whether the extra calls predicted unseen behavior.

Why can all three hidden tests pass after a nominal failure? All 52 such cases among the reviser’s 960 proposals used a nominal time of 18 ps per tooth. The hidden panel ran at 36 ps per tooth. Five collided at the original speed. Among the other 47, 22 violated clearance and support limits, 16 exceeded the support limit alone and nine missed clearance alone. The hidden conditions change several settings at once. They cannot isolate speed as the cause.

Use the test split from a complete AtomPile snapshot to count the four-condition results. All indices in a choice row refer to the same five proposals.

```python
from atompile.snapshot import Snapshot

snapshot = Snapshot("artifacts/snapshots/v1/atompile")
rows = [row for block in snapshot.batches("cycle_filter_choices", "test")
        for row in block.to_pylist() if row["policy"] == "self_play"]

def passes(row):
    return [ok and n == 3 for ok, n in zip(row["nominal"], row["hidden_passes"], strict=True)]

for rule in ("original", "filtered"):
    print(rule, sum(passes(r)[r["actions"].index(r[rule])] for r in rows))
print("any of five", sum(any(passes(r)) for r in rows))
```

### Reproduce the nominal filter

After verifying the original revision study, use the same project checkout and physical tables. Only `screen` and `challenge` integrate new trajectories. They resume from the validated measurements on disk and require the same compiled kernels.

```sh
python scripts/filter_cycles.py inputs
python scripts/filter_cycles.py screen --workers 6
python scripts/filter_cycles.py challenge --workers 6
python scripts/filter_cycles.py report
python scripts/filter_cycles.py verify --export
```

The screen saves the selected actions to `runs/cycle-filter/locked.json`. Its digest binds the candidate lists and the nominal measurements. The challenge refuses to start without that lock. The [two test tables](../cards/atompile.md#a-nominal-turn-before-selection) can be verified on another machine using `python scripts/filter_cycles.py check` with the two exports under `artifacts/atompile/{revisions,cycle-filter}` and the original drive tables. This reconstructs the motion records and work balances from the archive. It does not integrate the motion again.

## Does full-cycle training change which proposals to keep?

The [nominal filter](#does-one-nominal-turn-help-choose-among-five) needed extra simulation calls. We can instead keep the five-call budget and apply the [screen policy](robust.md#can-gpt-oss-learn-from-the-consequences-of-full-turns) learned from longer simulations on the training gears. It sees 50 short measurements per proposal. It is trained on the five highest probability GPT-OSS placements for each request. This study tests transfer to adaptive proposals, whose later moves depend on earlier readings.

### Prospective comparison

The [protocol](../configs/revision-transfer.json) is fixed before training the selector and evaluating any complete cycle on this panel. Use the 576 previously scored short histories from AtomPile. Skip positions 1–3 in each cell, used for the first complete rotations, and 4–11, used for the nominal filter. Use positions 12–19, eight per cell, on all 24 gear, load and speed combinations. This leaves 120 other requests. These are new combinations at the request level. Individual placements or operating conditions can recur across studies.

1. Preserve all five proposals in original order from each of six policies. Use the v1 ranking, the small editor independently and with GPT-OSS opening, the supervised reviser, the self-play reviser and the same reviser with feedback hidden. The last four start from the same placement as v1. The first answer alone is an extra one-call reference.
2. Keep each policy's original recommendation and apply two fixed selection rules to the same five proposals. The linear score comes from [paired training placements](robust.md#can-short-tests-pick-a-better-design). The self-play selector averages the three final probabilities of the screen-only model, trained on five training gear pairs. It never reads prompt states, proposal probabilities, policy identity or any test outcome. Record these choices before linking the new trial results.
3. Simulate every proposed placement on the four [transfer conditions](../configs/transfer.json) at 5 fs. Repeat nominal operation at 2.5 fs for the first request per cell. Store one motion per distinct physical setup. Regrade the same motion separately for each request. In addition to the three preselected answers, find the single best proposal in hindsight using the average across the four cases. This bound requires seeing the answers.
4. The primary estimate compares the **self-play reviser with the original top five**, applying the same screen-only self-play selector to both. Each receives five short 36-condition tests. The adaptive policy uses more language-model calls. Average delivery with failures zero over all four cases per request, then over 192 requests. Report 5th and 95th percentiles of 8,192 paired resamples within cells. Also compare the trained selector with the short-test winner and linear score, the proposals with and without feedback, both small editors, supervision and the hindsight bounds. Keep all these secondary comparisons separate from the primary estimate.

### What changed within five calls?

[Replaying the short tests](../reports/revision-screens.csv.gz) on each distinct proposed placement recovered every running best score and all 36-condition pass counts for the [six histories](../reports/revision-transfer.json) per request. These observations are known before applying the full-cycle policy.

| Source of five proposals | Shares the first action with v1, of 192 | Proposals shared with v1, of 960 | Requests with a robust placement, of 192 |
| --- | ---: | ---: | ---: |
| V1 top five | 192 | 960 | 34 |
| Small editor | 10 | 171 | 30 |
| V1 opening, small editor | 192 | 314 | 32 |
| Supervised reviser | 192 | 350 | 34 |
| Self-play reviser | 192 | 334 | 34 |
| Self-play with feedback hidden | 192 | 350 | 34 |

Using the original short utility to choose among five proposals, the self-play reviser and v1 returned **different designs on 158 of 192 requests**. The six methods proposed 5,760 actions, with 2,626 distinct combinations of request and placement. Including the finer nominal repeats, this gives 10,834 grades from 8,791 distinct physical motions. The repeated motions have the same dynamics and can still have different support limits. Identical solver builds can reuse a motion after checking its inputs and measurement digest.

```sh
python scripts/revision_transfer.py
pin=54868cc0e383ba48d396b5755f4210a4ed4c56eb838bfb4fde50b02a9e918a77
python scripts/revision_motions.py --pin "$pin" --measure --workers 3
python scripts/revision_motions.py --pin "$pin" --verify
```

Use `--freeze` on the first command to rebuild the short table from the original AtomPile and Machines directories. When reusing an earlier run, give the same ordered `--reuse` folders to both motion commands. Without them the schedule starts from scratch.

### Separating selection from grading

The [decision script](../scripts/revision_choices.py) reads only the saved short measurements, proposal lists and trained predictors. It commits 19 decisions per request, including the common opening, before the [grader](../scripts/revision_results.py) can access the motion results. The latter adds one hindsight choice per list. It recomputes every pass and failure, including for the discarded actions. To avoid inventing confidence scores for editor actions, the screen-only reader accepts an ordered list and the raw measurement dictionary directly.

After the cycle policies are fitted and exported, use the order below. Set the shell variable `digest` to the printed plan identifier from the motion run. Repeating the last command without the directory rechecks a completed report from its portable trials.

```sh
python scripts/revision_choices.py
python scripts/revision_choices.py --verify
python scripts/revision_results.py "runs/revision-transfer/$digest"
python scripts/revision_results.py
```

### Did the reviser generate better options?

**The evidence is inconclusive.** Under the same five-call budget and the same selector, switching from the top five to the self-play reviser changed average delivery by **+0.36 percentage point**. The paired 90% interval ran from −0.47 to +1.20. Both passed all four conditions on 25 of 192 requests. The reviser gained 16 individual passes and lost 18. Delivery on the 177 trials both passed rose from 63.92% to 65.85%.

Here are the [full-cycle results](../reports/revision-generalization.json) with the short-test selector trained by self-play applied to every row. Hindsight shows the mean delivery from taking the single best action on each list after evaluating the full conditions.

| Source of proposals | Delivery | Passes / 768 | All four / 192 | Hindsight delivery |
| --- | ---: | ---: | ---: | ---: |
| Original GPT-OSS ranking | 15.98% | 195 | 25 | 18.81% |
| Small editor | 16.45% | 197 | 28 | 19.70% |
| Editor with GPT-OSS opening | 16.57% | 196 | 28 | 19.60% |
| Supervised reviser | 16.45% | 195 | 27 | 19.21% |
| Self-play reviser | 16.34% | 193 | 25 | 19.14% |
| Self-play reviser without feedback | 15.96% | 190 | 26 | 19.18% |

The more useful intervention was **selecting from the existing sequence**. On the self-play reviser's five proposals, switching from its original recommendation to the trained selector gained 2.07 points (+1.07 to +3.19). With the linear score as the reference, the gain shrank to 0.71 point (−0.11 to +1.70). Among the measured combinations the linear predictor with the GPT-OSS opening and small editor delivered 17.15% and passed all four tests on 34 requests. These are secondary comparisons. They need a new panel before making a model selection claim.

The [3,648 decisions](../reports/revision-choices.json) were [published before scoring](https://github.com/NTitterton/atompile/commit/5efd893fd3cb183c52ae8c08511c0c9592f69202). The [2,626 distinct request and placement pairs](../reports/revision-grades.csv.gz) yielded 10,834 grades, including finer repeats. Of [8,791 physical motions](../reports/revision-motion.csv.gz), 5,507 required new simulations. The Mac reproduced the aggregate comparison from the Spark measurements.
