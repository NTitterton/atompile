# Ranking whole gear designs

The five-field adapter assigns a score to each tooth edit and each mounting decision. Its best individual choices can describe a machine it never saw win. In the [first test](synthesis.md#complete-cycles-on-reserved-requests) the selected checkpoint never cut either rotor. This follow-up trains the full-sized model to rank **complete assemblies**. We specified [the protocol](../configs/library.json) after that result and before measuring any candidate in this study. All earlier results and selected weights stay fixed.

[Fixed-speed results](#full-cycles-on-96-familiar-and-32-reversed-requests) · [Steady torque](#full-cycles-under-steady-torque) · [Design on a CPU](#build-a-gear-pair-from-nearby-training-examples) · [Compare drives](#measure-the-same-proposal-under-both-drives) · [Play a match](#play-without-loading-the-model)

## Form a library from training measurements

Use only the 36,864 original training motions. For each of S8–S8, S8–S16 and S16–S16, take 64 nominations from the admissible two-pitch measurements. Cycle over the combinations of three speeds and two signs. Within each combination, take the highest-utility remaining result at 6 nN with delivery as the priority. Ignore changes of registration or placement once a pair of edits has been nominated. Exclude the uncut pair. Keep the winning cuts, physical span, axial offset and tooth index.

At a new request, translate each nomination into the closest allowed mount. Snap the span and axial offset independently, with ties going to the smaller increment. Keep the requested ±1 Å span and ±3 Å axial bounds. Every action is still an ordinary legal five-field program. The first library entry is the unmodified pair at the requested center.

Test the 65 choices on 24 of the original **supervision** windows per mesh, using fresh perturbations. Include all three objectives and both support limits in the scoring, reusing each physical trajectory. Starting with the intact center, add whichever candidate maximizes the mean of each request's best available utility. Break ties by the candidate's mean utility, then nomination order. Stop at 16. For S16–S8, reverse the S8–S16 choices by interchanging the tooth edits, negating the axial target and reducing the index modulo eight. That rule is a hypothesis about transfer. No reversed motions contribute to the library.

## Adaptation

Keep the original language prompts and the measured uncut observation. For each of the 16 legal programs add the five log probabilities supplied by GPT-OSS-120B. Normalize these 16 sums as a single categorical distribution. A single forward pass now selects all five fields jointly.

- Start with the [locked supervised assembly adapter](../reports/assembly-lock.json). Re-evaluate the library on all 1,152 training windows under nominal operation, mounting error and overload. Use the same six objective and support combinations per window. Train on the highest robust utility in each of the 6,912 resulting requests. Keep the original rule that assigns one quarter of utility to nominal operation, one quarter to the mean and one half to the worst case.
- On 768 separate league requests, measure the 16 candidates over three pitches under the same three types of conditions. Play 16 independent matches per request per epoch. The opponent comes from the current policy half the time and a uniformly selected saved policy otherwise. Use the earlier margin payoff, leave-one-out gradient baseline, KL and entropy regularization. An outcome table allows repeated matches without repeating trajectories. Count matches and physical measurements separately.
- Select the greedy policy with the highest mean robust utility on the original 72 validation requests, now over six pitches with a fourth cold reversal. Include the initial checkpoint and record the best updated policy in each stage. Resolve ties in favor of the earlier checkpoint. The fixed engineering control is the single library entry per mesh with highest mean training utility. Use the corresponding S8–S16 index on the reversed mesh.

### Which model advanced

The [locked checkpoint](../reports/library-fit/locked.json) is self-play epoch seven. It started from the [first supervised epoch](../reports/library-fit/sft.json), selected from four epochs of imitation. The initial assembly adapter scored −0.3610 on the whole-program validation task. At each stage the decoder chose among the same 16 programs per mesh.

| Best validation epoch by stage | Mean robust utility | Passes in 288 trials | All four passed in 72 requests | Delivery with failures at zero |
| --- | ---: | ---: | ---: | ---: |
| Supervised 1 | 0.0587 | 183 | 29 | 48.36% |
| [Self-play 7](../reports/library-fit/rl.json) | 0.1254 | 195 | 32 | 51.85% |

Both choices edited at least one rotor on all 72 requests. A centered uncut pair was available. These are six-pitch **validation** measurements. The full-cycle results on independent requests determine whether the gain transfers.

The 224 supervised optimizer steps processed 7,243,608 prompt tokens. The 104 self-play steps processed 1,609,696 tokens in eight epochs. They covered 98,304 duels using 12,288 previously measured request and program combinations. The reported peak GPU allocation was 65.32 GB.

## Fresh evaluation

Use new requests for four ordered meshes, four signed loads of magnitude 510 or 1,260 pN nm, two periods of 32 or 52 ps and four distinct windows per combination. This gives 128 requests. Their physical operating windows do not overlap those of the previous training, league, validation or test sets. Keep the 96 requests on the three familiar meshes together and report the 32 reversed requests separately.

After locking the model, evaluate all 16 choices for every request. Test the unrestricted assembly adapter and the prior adjustment as well. Use a full engagement cycle with a 0.01 ps step. Share the nominal, misalignment, overload and cold reversal conditions. An exactly repeated action on the same request uses one measurement per condition. Record failures and the cost of constructing the library.

The primary contrast is the new recommendation against the **same library decoded by the previous adapter**, measuring how much retraining helps when the action set is held fixed. Secondary controls include the original proposal with no restriction, adjustment for the teacher prior, an exact uniform average, the single fixed engineering choice, and a per-request oracle with access to all measured results. Compare self-play and supervision separately. Resample paired requests within mesh, signed load and speed with 8,192 draws for 95% intervals. A membership advantage by itself cannot demonstrate that the model learned to use the request.

### Which programs did the model actually use?

The [sealed forecast](../reports/library-fit/forecast.json) commits to the full list of 128 responses before the new full-cycle runs. The parent restricted to this library chose the centered intact pair for every request. The supervised and self-play updates both chose an edit every time. Without restricting the parent to the library, it often picked a different mounting.

| Ordered mesh | Programs used by SFT | Programs used by self-play | Same choice as SFT | Same choice as fixed rule |
| --- | ---: | ---: | ---: | ---: |
| S8–S8 | 5 | 3 | 7/32 | 23/32 |
| S8–S16 | 3 | 2 | 25/32 | 27/32 |
| S16–S16 | 4 | 4 | 15/32 | 8/32 |
| S16–S8, reversed | 2 | 1 | 26/32 | 32/32 |

The last two columns compare self-play with the indicated approach. Each entry specifies an edit pair and a target mount. The physical spacing can still change across requests when the target is outside the available window. The self-play policy uses the fixed rule’s entry on 58 of the 96 familiar requests. On the reversal the two policies make identical choices, so any comparison with that rule on reversed pairs must tie.

### Full cycles on 96 familiar and 32 reversed requests

The [final evaluation](../reports/library.json) measured 2,300 distinct programs with four conditions each. The 9,200 simulations used 345,735,458 integration steps. Columns below show the mean robust utility, the number of passing conditions, the number of requests passing all four conditions and the fraction of supplied energy reaching the load with failures at zero. The first four columns refer to the familiar orders. The last two concern reversal of the S8–S16 pair.

| Policy | Utility | Passes / 384 | All four / 96 | Delivery | Reversed passes / 128 | Reversed delivery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Assembly parent, unrestricted | −0.2030 | 157 | 28 | 31.81% | 0 | 0.00% |
| Parent with edit correction | −0.1294 | 179 | 30 | 37.16% | 3 | 2.27% |
| Parent on the same 16 choices | −0.3137 | 133 | 19 | 27.66% | 0 | 0.00% |
| Supervised | −0.1065 | 198 | 34 | 41.61% | 44 | 33.07% |
| **Selected self-play** | **−0.0012** | **217** | **36** | **46.85%** | **44** | **33.07%** |
| Best fixed index in training | −0.0148 | 209 | 37 | 45.02% | 44 | 33.07% |
| [Eight nearest training requests](#how-much-can-a-simple-lookup-do) | 0.1219 | 254 | 40 | 52.56% | 51 | 37.95% |
| Uniform, exact expectation | −0.2150 | 169.38 | 25.50 | 35.64% | 4.69 | 3.51% |
| Best utility with hindsight | 0.3016 | 286 | 56 | 60.43% | 64 | 47.94% |

On familiar orders, the selected model improved utility by **0.3124** [0.2319, 0.3951] over the same 16 choices scored by its parent. That primary control always chose the intact center. The gain over the unrestricted parent was 0.2018 [0.1216, 0.2858].

Self-play improved utility over supervision by 0.1053 [0.0330, 0.1798]. Delivery improved by 5.23 percentage points [1.68, 8.88] across all 384 conditions. On their 179 shared passes, the delivered fractions were closer, 82.32% for self-play and 81.36% for supervision. Peak phase error averaged 0.119 versus 0.115 teeth.

The advantage over the fixed program remained uncertain at 0.0136 [−0.0219, 0.0497]. On the reversed requests that program reproduced every selected action. Better performance than an intact gear or the original policy does not establish that the model is best at adapting to a particular installation.

## Reproducing the physical tables

Build the original [training tables](data.md) and compile the contact kernels. The CPU stage consumes only `assembly_motion-train.parquet`, its receipt and the original CAD files. Each saved block covers one window. A shared support threshold or design priority does not change a trajectory. Recompute those rewards rather than repeating the dynamics.

```sh
python scripts/library_trials.py --workers 4
python scripts/library_trials.py --verify
```

The `--roles` option takes any of `screen`, `supervision`, `play` and `validation` in order. Complete the first before the others. Frozen receipts in `runs/library` record the selection order, mean coverage at each addition and the hashes of every measurement block.

### Fit and hold back complete cycles

The model stages use the [same CUDA environment](training.md) and parent caches as the five-field assembly study. `preflight` checks the parent, menus and prefix receipts without allocating the model. `inputs` verifies every measurement block. The fitter pairs each one with its request, because the simulator iterates in mesh order and the frozen prompts are shuffled. Both stages of optimization can resume after an interruption. `fit` writes the selection lock. `lock` can repeat the validation and contest checks without opening the test inputs.

```sh
python scripts/library_model.py preflight
python scripts/library_model.py inputs
python scripts/library_model.py fit
python scripts/library_model.py lock
python scripts/library_model.py predict --workers 7

# Freeze the two follow-up studies before running the first complete test cycle.
python scripts/repeat_edits.py predict
python scripts/repeat_edits.py check
python scripts/library_budget.py screen --workers 4

python scripts/library_model.py test --workers 14
python scripts/library_model.py verify
python scripts/repeat_edits.py test --workers 4
python scripts/repeat_edits.py verify
```

Only `fit` and `predict` require the GPU. Prediction reads one fresh two-pitch measurement of the intact center per request. It covers the same inputs for each policy. The program scores, restricted and unrestricted decisions and adapter files are hashed before any of the full cycles run. On restart, `test` checks already measured windows and completes any missing ones. `verify` requires every result to exist. It recomputes the operating conditions, rewards, paired contrasts and resampling intervals. All measurements use the same contact kernels as the [original study](synthesis.md).

The [teacher correction repeat](synthesis.md#does-the-corrected-self-play-model-generalize) needs the six decisions per window before the first complete library cycle. Its forecast command refuses a fresh prediction after opening the test panel. After the shared test, its verification checks 1,024 independently repeated control measurements against the original library results. The [screening comparison](#does-screening-four-proposals-help) records the choices at each budget before scoring them on the same tests.

### Rank a new operating window

Use a request like [the S8–S16 example](../examples/briefs/assembly.json). Supply the whole-program adapter and optionally keep the prediction for another machine. Choose new directories for the design and recording. The recording includes all five probability distributions and the projected menu can be reconstructed from its copy of `library.json`.

```sh
nanollm compose examples/briefs/assembly.json product \
    --adapter artifacts/snapshots/v1/nanollm-library --record-to my-recording
nanollm compose examples/briefs/assembly.json replay --recorded my-recording
nanollm compose examples/briefs/assembly.json shortlist --recorded my-recording --budget 4
nanollm view compare.html replay shortlist --labels Greedy Shortlist
```

The default proposal is the highest probability complete design. Raising the budget to four sends each of the four highest probability programs through the two-pitch screen and keeps the one with the best measured utility. Both modes export one complete nominal trajectory if engagement succeeds. Use `design.json` to inspect the probabilities and the short screens. Read `pair.json` for actual motion, assumptions and file hashes. A failed integration can still produce coordinates. See [how to repeat stresses](motion.md#repeat-a-particular-case) before judging a design.

```sh
python scripts/check_adapter.py library
python scripts/package_model.py library --forward reports/reader-library.json
python scripts/package_model.py library --check-only
```

The package annotation describes how to use the 16 complete programs with PEFT. Each row of `programs.json` applies to the supplied sample alone. Use `library.json` to project new requests. The adapter by itself provides five sets of field scores. Taking the most likely code within each field separately can return a program outside the training library.

### Check the selected program on the example

Run the two `--recorded` commands above with `examples/library/assembly` as the recording folder. The [saved scores](../examples/library/assembly/fields.json) came from one live GPT-OSS-120B call on the Spark. Rebuilding that choice on the Mac gave identical XYZ coordinates and MOL bonds, including every added hydrogen.

The [independent reader check](../reports/reader-library.json) measured 0.00570 total variation across the 16 legal programs. Both readers chose index 1, `060 159 200 303 400`. The native score assigned it 75.96% conditional probability and PEFT assigned 76.53%. Looking at individual fields gives a different picture. With bfloat16 outputs, PEFT tied `201` with `205` for separation and `402` with `413` for register. The native decoder ranked the latter first in each case. Rank complete legal programs when loading this adapter.

Both designs below missed the 8 nN limit on the nominal request. Each was tested under 15 conditions by `nanollm challenge replay shortlist`. The additional half-step nominal repeat agreed with the original decision for both. The load fraction here describes the nominal cycle, including inadmissible runs.

| Budget | Selected program | Atoms | Peak support | Nominal delivery | Passes / 15 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `060 159 200 303 400` | 14,816 | 8.40 nN | 62.93% | 1 |
| 4 | `048 113 201 306 402` | 15,384 | 10.89 nN | 70.03% | 2 |

Switching the first choice to steady torque kept the same atoms and mount. The load received 90.92% of the supplied energy, but late throughput fell to 88.67% of target and the trial failed its speed test. High fractional delivery can accompany too little useful motion.

### Read the tables in AtomPile

After verification, export the physical trials and the observed league from the training host. Add `--library artifacts/atompile/library` alongside `--assembly artifacts/atompile/assemblies` when packaging a subset.

```sh
python scripts/library_model.py verify --export artifacts/atompile/library
```

The [dataset card](../cards/atompile.md#whole-gear-programs) explains how to reconstruct a policy episode. The 6,912 training questions use the earlier sensor readings. The new targets and menu are in `library_prompts`. The 98,304 duels reuse 36,864 play measurements across 768 operating windows. Scores for the 72 validation and 128 test requests belong to their respective evaluation partitions.

## How much can a simple lookup do?

The [additional control](../configs/library-neighbors.json) was specified before testing any of the 128 fresh windows. It leaves model selection and all original comparisons unchanged. Its input is the structured request. It sees no center sensor. Filter the supervision windows to the requested pair, sign, support and design goal. Use Euclidean distance in span, axial offset, signed load and pitch time after dividing the four differences by 3 Å, 6 Å, 1,000 pN nm and 36 ps. Break distance ties by request ID. Average the robust utilities of each library entry at the eight nearest windows and take the best mean, keeping the lower index in a tie. For a reversed request, reuse the original pair with negated axial offset and the same signed load.

Use the same paired bootstrap as for the model comparison. A positive change for the language model on familiar mesh orders would indicate an advantage over this particular regression on training outcomes. Reusing library indices across windows assumes their meaning transfers after projection onto the nearest legal mount. Full-cycle rewards can disagree with the short training motions.

On the familiar orders the [eight-neighbor control](../reports/library-neighbors.json) won. Its utility exceeded the model's by 0.1232 [0.0482, 0.1992]. They agreed on 17 of 96 actions. The model won on 30 requests and lost on 49. On the reversed pair, the lookup led by 0.0545 [−0.0753, 0.1809]. That interval includes zero. Pass counts and work above come from the [one-proposal column of the budget comparison](../reports/library-budget.json), which used the identical ranking.

### Build a gear pair from nearby training examples

With Python 3.11–3.13, the [installed package](data.md#install-just-the-reader) and a C11 compiler, `nanollm compose --neighbors` runs offline in any directory. It uses the bundled [CPU model](../weights/gear-lookup.json.gz) and the two original Moore gear graphs. A private working directory holds the CAD input and compiled simulator. A full AtomPile download, language model and remote service are unnecessary for this path.

Save this [brief](../examples/briefs/lookup.json) as `lookup.json`. Load uses pN nm, pitch uses ps, support uses nN, and span and axial offset use Å. The support values in the fitted model are 6 and 10. Choose `delivery`, `tracking` or `reaction`. The model covers each order of the S8 and S16 gears. Keep the request within the [design range](../src/nanollm/synthesis/space.py).

```json
{
  "window": {"pair": "S8-S16", "span": 80.75, "axial": 0, "load": 900, "pitch": 50},
  "support": 6,
  "goal": "delivery"
}
```

```sh
nanollm compose lookup.json first --neighbors
nanollm compose lookup.json torque --neighbors --motor --budget 4
nanollm view choices.html first torque --labels "First choice" "Steady-torque selection"
```

The [first design](../examples/library/lookup.html) has 15,544 atoms and codes `038 102 205 300 406`. At prescribed speed it passed one full cycle with 57.15% delivery. The second command screened four proposals under steady torque. It selected the second-ranked program `057 124 206 300 412` with 15,344 atoms. That motor delivered 91.07% of the requested work. The two percentages have different denominators. The runs also change the search budget. Use the paired evaluation above to compare policies.

- `design.json` lists the eight training request IDs, the mean fitting utility of all 16 programs, screen readings and the selected program. A sensor reading appears in the record for comparison. Only the structured brief determines the neighbor ranking.
- `pair.xyz` and `pair.mol` give the chosen atomic coordinates. Both `prescribed.html` and `choices.html` show the fixed-speed replay. Read `torque/motor.json` for the steady-torque outcome and `torque/motor.npz` for its motion.
- At a budget of one, the short test measures the first proposal and cannot change it. Larger budgets allow the simulator to choose among the ranked entries. The `--neighbors` ranking uses fixed-speed supervision, even with `--motor`.

To reproduce the model in a checkout, verify the full dataset against the trusted manifest digest. The [exporter](../scripts/export_neighbors.py) reads only the training prompts, their utilities and the program menu. It checks the projection of each program onto each training window before retaining 6,912 feature vectors with 16 responses apiece. Tie-breaking uses the original training IDs. Regenerating the model from the standalone library tables on macOS and Linux gave identical uncompressed bytes.

```sh
python scripts/export_neighbors.py artifacts/snapshots/v1/atompile --sha256 "$PILE_SHA" \
  --check weights/gear-lookup.json.gz
```

To query the ranking directly, use `Lookup().rank(validate(spec))` with `Lookup` from `nanollm.library.lookup` and `validate` from `nanollm.synthesis.design`. Both work without a simulator. The [regression test](../tests/test_lookup.py) compares all 128 recommendations against the original independent baseline decisions.

### Choose the ranking and the drive separately

The [second CPU model](../weights/gear-motor-lookup.json.gz) estimates utility using measured torque-driven trials. It uses the same eight neighbors and the same program menu. Choose the ranking by the motor in the training data, then choose the simulator for scoring. Every command below uses a single proposal.

| Ranking | Test at prescribed speed | Test under steady torque |
| --- | --- | --- |
| Fit to fixed-speed measurements | `--neighbors` | `--neighbors --motor` |
| Fit to steady-torque measurements | `--motor-neighbors --fixed-speed` | `--motor-neighbors` |

```sh
nanollm compose lookup.json speed-ranked --neighbors --motor
nanollm compose lookup.json torque-ranked --motor-neighbors
nanollm view rankings.html speed-ranked torque-ranked --motor --labels "Speed ranking" "Torque ranking"
```

On the same [6 nN brief](../examples/briefs/lookup.json), the speed ranking selected `038 102 205 300 406`. It delivered 28.17 eV to the load. The output ran at 85.31% of target over the second half and failed the 90% cutoff. The torque ranking selected `057 124 206 300 412` on its first try. That design reached 94.45% and delivered 32.14 eV. Peak support fell from 4.95 to 3.03 nN. It was also the winner of the four-proposal screen above. The first-choice motor design's coordinates, bonds and both trajectories matched the four-proposal result byte for byte on the Mac.

Changing just the gear order to S16–S8 produced `024 157 206 306 404`. Its output ran at 77.36% of target over the second half. The larger input gear passed 91.43% of the supplied work to the load, yet the design received zero work credit because it missed both speed checks. The [paired results](#what-would-the-same-eight-neighbors-choose-under-torque) cover 128 test requests.

Use `Lookup(powered=True)` for the ranking alone. To check all 6,912 fitting vectors and 110,592 utilities from the full snapshot, run the exporter with `--powered`.

```sh
python scripts/export_neighbors.py artifacts/snapshots/v1/atompile --sha256 "$PILE_SHA" \
  --powered --check weights/gear-motor-lookup.json.gz
```

## Play without loading the model

[The arena](../src/nanollm/library/arena.py) needs Python 3.11 and PyArrow. It reads only the prompt and score tables for the requested split. In addition to the complete snapshot, `Arena.open` accepts the direct output from `scripts/library_model.py verify --export`. Pass the optional `sha` argument to check the manifest against a trusted SHA-256 digest.

```python
import random
from nanollm.library.arena import Arena

game = Arena.open("artifacts/snapshots/v1/atompile", "play")
rng = random.Random(7)
obs = game.observations[0]
move = rng.randrange(len(obs.programs))
result = game.step(obs, move, 0)
print(obs.prompt, obs.programs[move], result.utility, result.reward)

# Any callable from a single observation to a Python index can play.
games = list(game.play(lambda x: rng.randrange(16), lambda x: 0))
print(sum(match.reward[0] > 0 for match in games), len(games))
```

Each game lasts one move. The two competitors receive the same immutable observation. `programs` lists the five geometry codes for each legal action. Code strings retain their leading zeros. The result contains each side's chosen index, robust physical utility and zero-sum reward. Replaying the same pair on the same observation is deterministic. The arena exposes supervised labels through `teacher(obs)` only in the training split. A consumer can inspect the entire payoff table, so experimental separation remains the caller's responsibility.

```sh
python -m nanollm.library.arena artifacts/snapshots/v1/atompile --split play
python scripts/library_neighbors.py artifacts/atompile/library
```

Start with supervised labels in `train`. Use `play` to update policies, `validation` to choose a checkpoint and `test` for a final comparison. A fixed board cannot test an arbitrary new shape. Use the [physical environment](synthesis.md) for edits outside the library.

For a standard RL interface, use [`Duel.library` with Gymnasium or PettingZoo](../examples/drive/README.md#gymnasium-and-pettingzoo). It uses the same observations and payoff as `Arena`. The learner chooses a discrete row of the visible five-code menu. Even on training requests the wrapper keeps the teacher index and counterfactual scores private.

## Does screening four proposals help?

This [additional protocol](../configs/library-budget.json) tests the `compose --budget` rule. We fixed it before making predictions on the fresh library test set. The original one-choice comparison stays primary for evaluating the adapter. The question here concerns the value of additional simulator calls for deployment.

After the model and decisions are sealed, simulate every menu entry under the nominal load for two pitches at 0.02 ps. The intact center has already been observed. Keep the number of distinct proposals and the number of extra integrations separate. Count the center against the proposal budget when present and charge it zero extra integrations. All menus are fixed before looking at the outcomes from full rotations.

For each ordered list of proposals keep the highest nominal short utility among the first 1, 2, 4, 8 or 16. Retain the earlier proposal on a tie. Rank entries by joint log probability for each adapter. Use the eight-neighbor control's mean training utility for its ranking. Break ranking ties by lower menu index. The random control averages over every ordered sample without replacement. If a group of `g` equally scoring short measurements has `l` strictly lower entries, its probability of winning is the difference between the counts of size-`k` subsets of `l+g` and `l`, divided by the count of size-`k` subsets of 16. Divide this probability evenly among the `g` tied entries.

The primary comparison for this follow-up is the change in robust complete-cycle utility at four proposals versus one with the selected checkpoint, on 96 familiar-order requests. Evaluate exactly the same installation changes, overload and cold reversal as in the original library experiment. Use the same paired draws for uncertainty. Keep reversed requests separate. In each condition, delivery credit is delivered work fraction on an admissible run and zero otherwise. An extra short trial could select a worse machine under sustained load.

Run the extra screen after `library_model.py predict`. This step uses the predictions, supervision library and short sensor readings. It records a decision for every budget in `runs/library-budget/choices.json` without opening the complete-cycle measurements. Run the last two commands once `library_model.py verify` has checked the entire panel.

```sh
python scripts/library_budget.py screen --workers 4
python scripts/library_budget.py replay
python scripts/library_budget.py report
python scripts/library_budget.py verify
```

### What the extra tests bought

The [screen](../reports/library-budget.json) reused 128 intact readings and added 1,920 short runs totaling 6,457,101 steps. All 128 decisions at each budget could then be checked against independent full cycles. Here are the selected policy's results on familiar orders.

| Proposals | Utility | Passes / 384 | Delivery with failures at zero |
| ---: | ---: | ---: | ---: |
| 1 | −0.0012 | 217 | 46.85% |
| 2 | 0.1109 | 247 | 52.75% |
| 4 | 0.0484 | 239 | 50.36% |
| 8 | 0.0428 | 240 | 50.57% |
| 16 | 0.0093 | 234 | 49.43% |

Moving from one proposal to four raised utility by 0.0496 [−0.0207, 0.1172]. The primary interval includes zero. Screening **two** proposals gave the highest observed mean, a retrospective observation. An additional option can win a two-pitch test yet fail over a complete cycle.

Both the model and eight-neighbor lookup passed 239 trials with four proposals. The lookup dropped from 254 passes under its own first choice. Reversal behaved differently. Four proposals raised the model from 44 passes to 46 and the lookup from 51 to 63 of 128. The model gained 0.0474 [0.0205, 0.0782] in utility over one proposal on that smaller panel.

## Will a real motor constraint change which gears the model picks?

The first library study forces the input shaft to rotate at the specified speed. In the [motor study](torque.md) a steady torque could leave a gear train well below its requested speed. To train against this failure directly, the [powered comparison](../configs/motor-policy.json) changes the simulator used for the labels, league rewards and validation. Both policies start at the chosen assembly checkpoint. Keep every prompt, the initial two-pitch sensor reading, program menu, seed for model fitting, optimizer and split unchanged. Use the same number of epochs and opponents. Training covers the original 6,912 questions plus 768 play requests. This is a comparison of training regimens. Changes in fidelity, duration and number of disturbances can all contribute.

Use the [two freely accelerating shafts](radial.md#try-the-torque-source-and-spring-together), the 100 N/m guide and damping ratio 0.3. Apply the requested output torque times the speed ratio at the input, and use output drag calibrated at the target speed. Both shafts start turning at the target speed in the nominal condition. The other training condition reverses the load and starts from rest with a perturbed mounting. Run for four target pitches with a 20 fs maximum step. Validation covers 72 windows, each with eight target pitches at 10 fs and two additional stresses. The full test uses the same 128 operating points and exactly the same four conditions as the original library evaluation. Its duration is one engagement cycle **at the target speed**. Actual travel counts toward acceptance. Repeat all decisions for the first of four windows in every signed load, speed and mesh cell at 5 fs.

Before examining any powered test outcomes, lock the policy with the best validation utility and commit its predictions and both stage alternatives. The speed-controlled policy is selected independently by the original protocol. Do the new policies deliver more useful work when the speed control is removed? Measure load work divided by the target work, capped at one and set to zero on failure. Compare the average over all four cases for the 96 requests from the three trained mesh orders. Pair whole requests and resample within mesh order, signed load and speed with 8,192 draws. Keep the 32 reversed requests separate. Preserve every action from both tests, including blanks from failed engagement.

For training, give each passing measurement 0.5 plus a quarter of the work score and a quarter of a goal-specific score. Use the fraction of input work delivered for `delivery`, one minus peak phase error divided by 0.30 teeth for `tracking`, and one minus peak reaction divided by the support limit for `reaction`. Clip components to [0, 1]. A failure starts at −1 and recovers up to a quarter each for elapsed fraction, late speed within 100% of target on a linear scale and remaining support margin. No engagement gives −1. Combine as in the original teacher, giving a quarter to nominal, a quarter to the mean and half to the worst. The goal component affects training and validation. Successful work remains the primary outcome for every prompt.

### Train the steady-torque variant

First finish and freeze the 16-program library from the original training split. Keep both adapters' output folders separate. Run these commands on the host that owns the measurements, shared prefix cache and CUDA environment. `motor_trials.py` needs only the CPU environment. Use the original unmodified CAD and native binaries. The default free space reserve is 750 GB, adjustable with `--reserve-gb`.

```sh
python scripts/motor_trials.py supervision play validation --workers 12
python scripts/motor_trials.py supervision play validation --verify
python scripts/motor_model.py inputs
python scripts/motor_model.py fit

# Finish the original library prediction stage before making the paired forecasts.
python scripts/motor_model.py predict
python scripts/motor_model.py verify
python scripts/motor_trials.py test refine --workers 10
python scripts/motor_trials.py test refine --verify
```

The variant writes its checkpoints to `runs/motor-policy` and its exported library adapter to `artifacts/alternatives/nanollm-motor`. The predicted five-code programs work with the same `nanollm compose` command as the original library. For this adapter, `compose` defaults to the [torque-and-guide simulator](radial.md#try-the-torque-source-and-spring-together) and also saves the prescribed-speed control. Use `--fixed-speed` for the latter alone.

### Which steady-torque policy advanced?

The initial assembly checkpoint scored −0.0734 on eight-pitch motor validation. Four [supervised epochs](../reports/motor-fit/sft.json) exposed the adapter to 7,243,608 tokens. Eight [self-play epochs](../reports/motor-fit/rl.json) added 1,609,696 tokens over 98,304 duels. These duels reuse 12,288 program measurements across 768 play requests. The [locked policy](../reports/motor-fit/locked.json) is self-play epoch five.

| Validation checkpoint | Mean utility | Passes out of 288 | All four out of 72 | Delivered fraction of input work, failures at zero |
| --- | ---: | ---: | ---: | ---: |
| Supervised epoch 4 | 0.2912 | 196 | 28 | 66.20% |
| Self-play epoch 5 | 0.3266 | 202 | 30 | 68.14% |

Each mesh contributes 24 mounting windows. S16–S16 passed all four conditions on 14, S8–S8 on 11 and S8–S16 on five. On S8–S16 the mean utility barely reached break-even, moving from −0.0552 to −0.0031. This comparison uses the validation set that chose both epochs. The separate test measures **work relative to the requested work**. A slow gear train can deliver a large fraction of its input work while missing the target.

### Did steady torque change the proposals?

Yes. Changing the training conditions changed **both** the cuts and the mount on 76 of the 128 requests. The other 52 programs were identical. The [forecast record](../reports/motor-fit/forecast.json) covers every window, including the reversed mesh. Each column counts how often the selected motor policy matched a particular control. Each row has 32 windows.

| Mesh order | Speed-controlled policy | Supervised motor policy | Best fixed index in motor training | Centered and intact |
| --- | ---: | ---: | ---: | ---: |
| S8–S8 | 4 | 19 | 6 | 4 |
| S8–S16 | 18 | 28 | 19 | 0 |
| S16–S16 | 6 | 13 | 11 | 0 |
| S16–S8, reversed | 24 | 22 | 24 | 0 |

The motor policy chose to edit at least one rotor on 124 requests. The two trained policies agreed least on the familiar equal-sized gears. Only eight reversed requests could distinguish them in the full-cycle comparison.

### Full cycles under steady torque

The [torque-trained policy](../reports/motor-policy.json) scored **64.71% of target work**, versus 58.65% for the policy trained with the input speed fixed. Both used the same input torque and compliant guide. Over the 96 familiar windows, the primary paired gain was **6.06 percentage points** with a 95% interval of 2.17 to 10.00. The motor policy won 38 windows, lost 23 and tied on 35. Training changed the durations and disturbance set as well as the drive law.

Each request has four conditions. A pass requires acceptable engagement, speed, support, clearance and work accounting. Target work credit is capped at 100%. Delivery measures the fraction of the actual input work reaching the load. Failures count as zero in both columns. The hindsight choice maximizes credit among the 16 available programs using all four test outcomes.

| One proposal per familiar request | Target work | Passes / 384 | All four / 96 | Delivery |
| --- | ---: | ---: | ---: | ---: |
| Original policy trained at fixed speed | 58.65% | 240 | 46 | 61.10% |
| Motor, supervised epoch 4 | 61.19% | 250 | 48 | 63.64% |
| **Motor, self-play epoch 5** | **64.71%** | **265** | **49** | **67.41%** |
| Best fixed index by mesh in motor training | 62.29% | 255 | 49 | 64.81% |
| [Eight neighbors with motor scores](#what-would-the-same-eight-neighbors-choose-under-torque) | 66.58% | 273 | 51 | 69.39% |
| Centered and intact | 42.21% | 176 | 33 | 44.32% |
| Uniform, exact expectation | 46.39% | 190.56 | 31.94 | 48.38% |
| Best target work with hindsight | 76.33% | 312 | 64 | 79.43% |

**How much came from self-play?** Relative to supervision on this motor, the league added 3.52 points of target work [0.38, 6.78]. Of the 265 passes, 243 also passed under supervision. On those shared successes the two delivered 97.78% and 97.84% respectively. The benefit came from additional successes. The motor policy passed 72 nominal, 70 misaligned, 66 overloaded and 57 cold reverse starts. Supervision passed 65, 64, 62 and 59 respectively. The estimated gain over one fixed program per mesh was 2.42 points [−0.56, 5.51].

**Which gears improved?** The S8–S8 pair accounted for 24 of the 25 additional passes over training at fixed speed. On the reversal, the two policies tied on 31 windows. The original policy won the other window. A cold reverse start within a panel changes the direction of spin. The reversed mesh in the last row exchanges the driver and follower.

| Driver → output | Trained at fixed speed | Motor supervision | Motor self-play | Motor self-play target work |
| --- | ---: | ---: | ---: | ---: |
| S8 → S8 | 74 | 87 | 98 | 71.04% |
| S8 → S16 | 45 | 40 | 46 | 33.20% |
| S16 → S16 | 121 | 123 | 121 | 89.88% |
| S16 → S8, reversed | 45 | 37 | 41 | 30.88% |

Counts are out of 128 conditions per row. On the 226 shared successes on familiar meshes, the motor and original policies delivered 97.81% and 97.76% of input work. Their average peak reactions were 2.57 and 2.63 nN.

**Step size and fixed-speed control.** Repeating 2,048 measurements at 5 fs changed seven pass verdicts, five losses and two gains. None involved the two selected policies or the supervised motor baseline. On that subset the torque-trained policy kept 82 passes in 128 conditions and the original policy kept 75. The maximum step had been 10 fs. Testing the same selections with the input speed prescribed and both axes fixed gave 235 versus 217 passes of 384. There the delivery gain of 2.21 points [−1.52, 5.99] was uncertain.

### What would the same eight neighbors choose under torque?

The [lookup](#build-a-gear-pair-from-nearby-training-examples) was the strongest of the tested prescribed-speed policies on familiar meshes. For a secondary comparison, keep its eight training request IDs, distance function, program order and ties fixed. Average the **motor supervision** utilities of those same neighbors instead. This replaces only the rewards used for ranking. All 6,912 training prompts and 16 programs per prompt are shared. Neither lookup sees the powered validation, play or test scores.

We added this comparison during the motor test simulations. Its [predictions](../reports/motor-fit/neighbors.json) were saved separately before reading the motor test outcomes. The original study and its primary comparison were already locked. The new control changed 100 of 128 decisions compared with the speed lookup. It differed from the selected motor adapter on 84 requests. The original CPU command `--neighbors --motor` still uses the prescribed-speed ranking and measures the resulting proposals under torque.

The [motor lookup](../reports/motor-neighbors.json) passed 273 of 384 familiar conditions and 60 of 128 on the reversal. The lookup using fixed-speed labels passed 259 and 50 when tested under the same motor. The model's target work relative to the motor lookup differed by −1.87 points [−5.24, 1.55] on familiar orders. On the reversal, its 30.88% fell short of the lookup's 44.17% by 13.29 points [6.09, 21.14]. They tied on 23 windows. The lookup won the other nine. This is the strongest measured control on the reversed order. It uses the S8–S16 training examples with the sign of the axial offset flipped.

To reconstruct the forecasts from the training files, run the first command below. After the powered export, the second command reconstructs the same neighbors and choices from its training split alone before scoring the test decisions. It compares work credit, passes and delivery over the original four challenges. The half-step repeats are excluded. The final command checks a previously saved result against either the standalone powered tables or a complete snapshot.

```sh
python scripts/motor_neighbors.py forecast
python scripts/motor_neighbors.py report
python scripts/motor_neighbors.py check artifacts/snapshots/v1/atompile
```

### Compare the trained policies on both motors

Once the prescribed-speed library has been exported, use the model environment to verify the forecasts and game ledger. The report pairs the main outcomes at the steady torque with a secondary measurement. It finds how the **same programs** performed under the original speed controller. Every test program is already measured under both boundary conditions. This comparison does not require any new integration. A driver commanded to turn through a fixed angular distance can draw a different amount of energy from one that receives a steady torque.

```sh
python scripts/motor_report.py
python scripts/motor_report.py --verify --export artifacts/atompile/powered
python -m nanollm.library.arena artifacts/atompile/powered --powered --split play
python scripts/check_rl.py powered artifacts/atompile/powered
```

Use `Arena.open(snapshot, "train", powered=True)` for supervised imitation and `Arena.open(snapshot, "play", powered=True)` to train against independent opponents. The same flag works on the [Gymnasium and PettingZoo interface](../examples/drive/README.md#gymnasium-and-pettingzoo). The powered arena reads only the two small prompt and reward tables for the requested split. Both motors present identical text to competitors. The flag selects the measured environment in which they play.

### Measure the same proposal under both drives

A saved prediction contains the probability of every legal field and its exact 16 programs. `compose` recognizes the powered adapter from its training receipt. It screens each of the top `--budget` programs over four nominal pitches of steady torque on a 100 N/m guide. It then measures the winner over a full cycle, or the number of pitches requested. The supervised training reference in the prompt always comes from the original prescribed-speed screen. This keeps the input to the language model fixed.

```sh
nanollm compose examples/briefs/assembly.json artifacts/powered-example \
  --recorded examples/library/motor
nanollm compose examples/briefs/assembly.json artifacts/control-example \
  --recorded examples/library/assembly --motor
```

For a live prediction, substitute `--adapter artifacts/snapshots/v1/nanollm-motor` for the first recording. Add `--record-to` with a new folder to retain the field predictions. Each motor experiment writes the [same atomic and bond files](synthesis.md) and two separate measurements of the chosen design.

| File | Measurement |
| --- | --- |
| `motor.json` and `motor.npz` | Constant torque, moving output guide, work, speed, heat, pass or fail and individual failure reasons. The NumPy archive holds `trace` and `columns` if the pair seated. |
| `pair.json` and `motion.npy` | Prescribed input speed and fixed axes. The original viewer and challenge panel use this control. |
| `design.json` | Training condition, ranking, screen results, selected program and hashes of both measurements. |

To compare drive conditions, read `motor.json` and `pair.json` in the **same folder**. Both start at the same phase. This comparison changes the actuator and the output support together. A motor that cannot maintain speed can still transfer energy efficiently. Check `late_throughput`, `credit` and `failures` alongside delivery. To compare policies, keep the drive and number of proposals identical and change the recording. With one proposal each policy gets its first choice. With more, the short simulations can change the choice. Force the original two-pitch ranking and prescribed-speed evaluation using `--fixed-speed`.

### Watch both motors on the same clock

Open [the two S8–S16 proposals](../examples/library/motor.html) and press **Play**. The orange gear drives the teal one. Change either drive to **Fixed speed** to replay the same atoms, tooth register and initial angles with an actuator on the input and a fixed output axis. In both views the line marked by dots is the target. The measured output turns can fall short even when the pair finishes the 800 ps trial and the support forces stay low.

A live GPT-OSS-120B call on the Spark gave the [recorded ranking](../examples/library/motor/fields.json) for the [8 nN request](../examples/briefs/assembly.json). The native reader assigned 96.53% of the probability within the library to index 1. [PEFT](../reports/reader-motor.json) assigned 96.42% to the same program. The total variation distance over the 16 legal choices was 0.00113. These are probabilities of selecting a program. They do not estimate its chances of working.

| Steady torque at 450 pN nm | First choice | Best of four |
| --- | ---: | ---: |
| Program | `060 159 200 303 400` | `057 124 206 300 412` |
| Atoms | 14,816 | 15,344 |
| Second-half output speed relative to target | 88.67% | 94.45% |
| Peak support | 5.20 nN | 3.03 nN |
| Work received by the load | 28.58 eV | 32.14 eV |
| Work delivered relative to supply | 90.92% | 97.39% |
| Work credit relative to target after checks | **0%** | **91.07%** |

The first program missed the 90% lower speed limit. The four-pitch screen selected the model's second choice. It passed the full nominal motor trial. The [CPU lookup](#build-a-gear-pair-from-nearby-training-examples) also found the second design on a related request with a 6 nN limit. Its XYZ and MOL files matched byte for byte.

The separate **fixed-speed** stress test gave 1 pass in 15 for the first design and 11 in 15 for the second. The nominal decisions held at half the step size. Fixed-speed delivery fell from 62.93% to 60.76%, reversing the ordering under steady torque. These two control measurements do not enter the motor score.

To reproduce the comparison offline, run the following in a checkout with the simulator installed. The final command reads the portable files and can run separately without the CAD or model. With one design it opens both drives for that design. With more it requires the same parent gears, load, target speed, duration and force limit.

```sh
nanollm compose examples/briefs/assembly.json first --recorded examples/library/motor
nanollm compose examples/briefs/assembly.json four --recorded examples/library/motor --budget 4
nanollm challenge first four --workers 2
nanollm view motors.html first four --motor --labels 'First choice' 'Best of four'
```

The player needs a seated design and both traces. It verifies the linked design, geometry and motion files, checks the starting angles, recomputes the motor verdict and work from every integration step, then samples the traces for display. The display retains the endpoints, the motor's halfway reading and the extrema of guide travel. An early stop holds its last pose.

## Is it worth screening four proposals under torque?

A [follow-up](../configs/motor-budget.json) tests the powered `compose --budget 4` command. The original [torque comparison](#full-cycles-under-steady-torque), the fixed-speed [budget study](#what-the-extra-tests-bought) and the worked example above inspired this question. The model rankings and 128 requests already exist. Only the installation errors and longer challenges are fresh.

For each of the two trained motor policies, the eight-neighbor torque lookup and one uniform permutation per request, run four short warm simulations. Save both the first suggestion and the program with the highest four-pitch utility, favoring the earlier proposal on ties. Include the single fixed training choice for each mesh. Everyone uses the same 16 programs. A shared program needs only one simulation per condition.

Seal the decisions before the longer test. For each request draw a new starting tooth, spacing error within ±0.25 Å, axial error within ±0.9 Å and interaction diameter within ±1%. Compare four duties on that same installation. Use a warm start, a warm start with 25% more load and 12.5% less time per pitch, a cold start and a cold reverse start. Each run covers two nominal common cycles with no reset in the middle. Repeat all selected programs at half the step on one of four requests per ordered gear pair, signed load and pitch cell.

The primary comparison is the motor self-play checkpoint's mean work credit after four proposals versus one, on 96 familiar-order requests. Each pass earns its fraction of ideal work capped at one. Failures receive zero. Resample whole requests within each cell 8,192 times. Report the reversed pair separately. The new test measures sensitivity to a longer, shifted operating panel on known requests. It cannot establish performance on new requests or new gear families.

### The choices before two cycles

The [sealed choices](../reports/motor-budget-choices.json) use 1,190 distinct four-pitch measurements and 10,036,000 steps for the 128 questions. The four-call rule changed 68 self-play choices, 76 supervised choices, 60 lookups and 97 random first proposals. Across the policies there are 560 different combinations of request and deployed program. The finer step repeats 142 of them. Both readers recover the original top choice and the same eight neighbors on every request.

### Two cycles on each installation

Screening helped on warm starts. It **lost three installations that passed all four duties**, each with a new failure on a cold reverse start. The four-proposal rule gained no new all-duty passes for the self-play policy. Keep the first pick as a benchmark when testing a more expensive selection rule.

| Ranking | Duties passed out of 384 | All duties out of 96 | Mean target work credit |
| --- | ---: | ---: | ---: |
| One fixed choice per mesh | 259 | 48 | 63.16% |
| Supervised, first → screened | 244 → 258 | 43 → 47 | 59.66% → 63.22% |
| Self-play, first → screened | 260 → 266 | 48 → 45 | 63.47% → 65.03% |
| Nearest examples, first → screened | 263 → 267 | 49 → 47 | 64.06% → 65.09% |
| Uniform permutation, first → screened | 195 → 232 | 36 → 40 | 47.32% → 56.37% |

The [two-cycle report](../reports/motor-budget.json) puts the primary gain at **1.56 percentage points**. Its 95% paired interval spans −1.01 to +4.22. Self-play improved work credit on 30 requests, lost on 15 and tied on 51. After screening, self-play and the lookup differed by −0.06 points [−2.14, +1.83]. These tests use common installations, so only compare rows from this table directly.

For self-play, warm starts improved from 71 to 77 passes and warm overloads from 72 to 76. Cold starts went from 58 to 60 in the original direction and 59 to 53 in reverse. On the 245 duties that passed both selections, mean delivery to the load went from 97.82% to 97.96% of supplied work and mean peak reaction fell from 2.55 to 2.46 nN. This comparison excludes 15 duties lost and 21 gained. The credit column counts failures at zero.

On **32 requests with the gears reversed**, self-play went from 35 to 39 passes in 128 tests. All four gains came on one request. The screened lookup passed 63 and matched all 39 self-play successes. The two scored 45.68% and 29.25% target work credit respectively. Both passed every duty on six requests. This exploratory comparison reuses the reversed gear pair from the previous study.

Of 568 motions repeated at 5 fs instead of 10 fs, three gained a pass and four lost one. The self-play first pick changed no verdicts in its 128 repeats. The screened choice gained one and lost one. Treat individual near-limit verdicts as sensitive to numerical error.

### When does a short motor test give the wrong verdict?

The [plan](../configs/motor-budget.json) calls for counting late failures. To distinguish a change in duration from the changes in mounting and drive, compare three readings of **the same motion**. Reintegrate each ordinary two-cycle measurement from its original starting point. Require the original two-cycle result to match in full. Score the first four pitches, the first common cycle and the full two cycles at the same step without resetting. A cycle here means the allotted time for the tooth pattern to repeat at the target speed.

A late failure passes at one cycle and fails at two. Count the opposite transition separately. Report both by duty for the self-play policy and lookup, each with one and four proposals. Keep full-duration decisions and target work as the primary comparison. These four-pitch prefixes use the **hidden conditions**. They cannot be used in the four-proposal selection.

For a check on truncation, rerun both shorter durations independently for the first tested program in the first request of each pair, covering all four duties. Verify verdicts, elapsed steps and work. This diagnostic uses only the original decisions and measurements.

The [timing audit](../reports/motor-prefixes.json) matched every original result across 2,240 trajectories and 255,415,200 steps. The 32 independent shorter simulations agreed with the corresponding prefixes. The last two columns count changes between one and two cycles. They refer to individual duties, so one installed design can contribute more than once.

| Gear order and proposals | Four pitches | One cycle | Two cycles | Lost a pass | Gained a pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar, self-play first | 216 | 259 | 260 | 2 | 3 |
| Familiar, self-play screened | 226 | 267 | 266 | 7 | 6 |
| Familiar, lookup first | 215 | 264 | 263 | 6 | 5 |
| Familiar, lookup screened | 223 | 266 | 267 | 5 | 6 |
| Reversed, self-play first | 40 | 37 | 35 | 2 | 0 |
| Reversed, self-play screened | 42 | 41 | 39 | 2 | 0 |
| Reversed, lookup first | 53 | 58 | 53 | 7 | 2 |
| Reversed, lookup screened | 60 | 64 | 63 | 4 | 3 |

For screened self-play on the familiar order, **13 of 384 verdicts changed** even though the pass count fell by just one. Six installations lost a pass on seven duties. All seven failed the second-half speed limit. Four were warm overloads on S8–S16. In request 32 the output averaged 90.9% of the target speed during the second half of the first cycle and only 36.6% in the second cycle. The same installation narrowly missed the limit under its normal load too.

A four-pitch reading can also reject a design too early. On the same screened selections, 18 passes at four pitches were lost by two cycles, while 58 failures became passes. Of those 58 recoveries, **55 started from rest**. Test duration changes which part of startup counts toward the speed criteria. This diagnostic does not identify permanent failure or guarantee performance after two cycles.

### Reproduce the motor budget test

Use the original motor predictions, the [lookup weights](../weights/gear-motor-lookup.json.gz), the assembly part table and the same compiled CPU kernels as the motor study. The longer simulations read the saved decisions. Removing `--workers` checks the requested stage without creating additional trials.

```sh
python scripts/motor_budget.py screen --workers 6
python scripts/motor_budget.py screen
python scripts/motor_budget.py cycles --workers 8
python scripts/motor_budget.py report
python scripts/motor_budget.py check
python scripts/check_motor_prefixes.py --workers 6
python scripts/check_motor_prefixes.py
```

The original model predictions are `runs/motor-policy/predictions.json`. Each receipt identifies the input requests, ranked programs, code, kernel build and measurements. Keep the original receipts and use a separate checkout for a different binary build. Generate new outputs there by moving the two budget reports and the timing report aside before running the first command. The independent reader checks work, energy, inertia, contact settings and all decisions from the saved files. This separate comparison does not alter the v1 motor split or rankings.
