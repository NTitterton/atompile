# Which load will break the prediction?

When you cut two paths at once, the wheel can twist more than you would expect from either cut in isolation. [Four Cuts](four-cuts.md) already gives us a spring estimate of the response to eight loads on each of 207 balanced wheels. Eleven have a full force record. This leaves **196 wheels and 1,568 outcomes** to predict before we open their measurements.

We have two questions. Can a model estimate the chance that each test passes? Can a second model learn which test to question?

## The target

Take an unfamiliar wheel. Apply a torque of 1,070 pN nm along each of four diameters in both directions, one load at a time. The answer is **pass** only if a load settles without damage, the twist in that direction lies between 20 and 40 millidegrees inclusive, and the wheel recovers on release. A stopped or inconclusive solve gives zero credit. Keep it in the denominator. A missing record blocks scoring.

The [rules](../configs/eight-signs.json) fix one primary comparison. Compute the mean squared error of the predicted probabilities against those eight binary answers for each wheel, then average over the 196 wheels. This is the Brier score. A forecast of 0.9 costs 0.01 for a pass and 0.81 for a failure. Lower is better. Compare **GPT-OSS-120B after self-play** with a regularized logistic regression trained on exactly the same historical answers.

[All Cuts](all-cuts.md) tests the rankings fixed by an earlier experiment. Eight Signs uses the same new physical results to judge a different task. It cannot change that ranking experiment. We published all predictions before reading the force results on these 196 wheels.

[First Miss](first-miss.md) reuses these probabilities for a second decision. How many loads would it take to decide which wheels qualify if we stopped at the first zero?

## What is available before a force test?

| Training source | Wheel and torque combinations | Signed answers |
| --- | ---: | ---: |
| [Service loads](../reports/service-loads.json) | 36 | 288 |
| [Return exchange](../reports/return-exchange.json) | 21 | 168 |
| [Trim loads](../reports/trim-loads.json) | 13 | 104 |
| [Trim exchange](../reports/trim-exchange.json) | 7 | 56 |
| [First nominations](../reports/four-cuts.json) | 11 | 88 |
| **Total** | **88** | **704** |

The forecaster reads total mass, nominal torque and eight estimates of twist. For the new wheels each estimate starts with the corresponding measured twist on Move 42 and scales it by the ratio of parent to child spring stiffness in that direction. These estimates incorporate all the cuts together. The older studies used their own calibrations. Keeping their recorded estimates respects what was known when each wheel was proposed.

The 88 training examples include repeated levels on one gear. The 196 new drawings reuse the same parent and often share carbon paths with a training drawing. This tests transfer within a family. The 1,568 answers do not constitute independent evidence of behavior on arbitrary machines.

## What changes during self-play?

1. **Start with a spring estimate.** Use the signed distance from the nearer edge of the permitted band in millidegrees, limited to ±6. A positive value means the estimate sits inside the band. Convert this distance into a probability with a logistic curve.
2. **Teach two players.** Train one adapter to adjust those probabilities toward the measured outcomes. Train a separate inspector to favor the loads on which the initial curve made large errors.
3. **Play against each other.** Half the weight is uniform across the eight signs. The inspector allocates the other half to the signs it wants to question. It earns the forecaster’s squared error. The forecaster minimizes the same cost. Both pay a penalty for moving too far from their own supervised distributions.
4. **Keep the controls.** Train an equal-length branch against the frozen supervised opponents. Compare with the initial curve, the hard twist limit, the historical frequency, a fitted logistic model, the unchanged GPT-OSS model and both supervised players. Three seeds and four cyclic presentations per case give one mean probability per physical sign.

The experiment predicts static test outcomes. It cannot establish that a gear will start, run efficiently, survive heating or be possible to fabricate.

## Recreate the examples

The [inputs](../reports/sign-examples.json) contain 491 passes and 213 failures in training. The other rows contain estimates only. There are **5, 35, 77 and 79** new drawings with one through four cuts respectively. The [reader](../src/atompile/eight_signs.py) checks that every earlier study outside Four Cuts has different masses. For the 11 Four Cuts training wheels it compares the exact set of removed carbon indices by digest, checks the original spring forecasts and excludes the wheels from evaluation. Each of the 207 deletion sets is distinct.

Use the [project environment](../AGENTS.md#checks). From the project root run

```sh
python scripts/workshop/eight_signs.py check
python -m pytest -q tests/test_eight_signs.py tests/test_sign_models.py
```

Use `record` in place of `check` to extract a missing file. The [statistical control](../src/atompile/sign_models.py) fits one logistic model to all 704 signs. It uses the distance to the nearer twist limit, the mean and worst distances on the same wheel, total mass, applied torque, eight indicators for the sign and eight interactions between the sign and the distance. A unit squared-norm penalty applies to slopes only. We checked that reversing the training rows changes no coefficient by more than 10⁻⁸. All controls read the same angles rounded to millionths of a degree.

## Read the eight predictions

Each prompt first shows all eight estimates. The model then sees eight queries such as `Q37+ 40986=`. Here the estimate for a positive load on the 3–7 diameter is 40.986 millidegrees. At the equals sign we collect two logits, one for `0` and one for `1`. No digit is actually inserted. Later questions cannot read an earlier decision.

The four orders start on diameters 0–4, 1–5, 2–6 and 3–7. Each physical label stays with its angle throughout. The two traversals reproduced **1,136 unique contexts**, each with 255 tokens before padding, and confirmed all 18,176 possible single-digit continuations. The [receipt](../reports/sign-tokens.json) identifies the tokenizer and the input and position tensors for each block. Eight answers share the computation of one prefix.

Use the [training environment](../AGENTS.md#checks) and the pinned GPT-OSS-120B tokenizer under `CHECKPOINTS`. Use `record` to replace `check` only for a fresh extraction.

```sh
sign_plan=705a140eecdd44e1d5dad58e95ebebbbfa6808b1f6e25165f0d86865f2a8fa33
python scripts/workshop/sign_prompts.py check --plan "$sign_plan" --checkpoints "$CHECKPOINTS"
python -m pytest -q tests/test_sign_prompts.py
```

## Fit and audit both adapters

The [trainer](../src/nanollm/workshop/sign_fit.py) freezes the 35-layer prefix. Each player adapts the last attention block’s query, key, value and output projections at rank 16 with scale parameter 32. This gives **331,776 trainable parameters per player**. Neither the class labels nor the opposing player’s actions enter the text.

For each sign, subtract the frozen difference of the two logits from the adapted difference. Add that change to the spring margin for the forecaster. For the inspector, apply softmax directly to the eight changes. The [game](../src/nanollm/workshop/sign_game.py) computes exact expectations over the eight signs. A gradient stops at the other player’s policy in each objective.

Each seed uses six supervised epochs. Both four-epoch follow-ups begin from those same weights, with new optimizers and identical batch orders. The two branches differ only in which opponent supplies the probabilities. All three seeds together require **924 updates of each player** on 14,784 context presentations. These reuse 88 physical examples.

Set `MODELS` and `SCORES` to two new directories and `CHECKPOINTS` to the parent of the pinned checkpoint. Run the full update on an exclusive GPU in the training environment.

```sh
sign_tokens=045a37e43b1e129114b967bf5818f32331ae7c78bdabb07357d18980a3677c51
audit=scripts/workshop/sign_audit.py
python "$audit" preflight --tokens "$sign_tokens" --checkpoints "$CHECKPOINTS"
python scripts/workshop/sign_fit.py --tokens "$sign_tokens" --checkpoints "$CHECKPOINTS" \
    --output "$MODELS" --scores "$SCORES"
python "$audit" verify --tokens "$sign_tokens" --checkpoints "$CHECKPOINTS" \
    --output "$MODELS" --scores "$SCORES"
```

Use `record` before `verify` when creating the receipt. The [replay](../src/atompile/sign_review.py) recalculates all losses and gradients with respect to both raw digit scores in NumPy, using explicit derivatives. It checks the recorded adapter gradient norms for finite values and file digests but does not repeat the backpropagation through GPT-OSS on the CPU.

### Did the players learn the historical cases?

The [Spark run](../reports/sign-fit.json) produced 18 distinct adapters. The table shows the forecaster’s mean squared probability error **during** each phase, averaged over three seeds and the batches of the indicated epoch. Those batches reuse the same 88 signed outcomes as the weights change.

| Phase | First epoch | Last epoch |
| --- | ---: | ---: |
| Supervised | 0.12796 | 0.13034 |
| Opponents held fixed | 0.12203 | 0.11859 |
| Self-play | 0.12206 | 0.11881 |

The supervised loss uses log probabilities. Its Brier score rose slightly. Both follow-ups lowered the Brier score on the training batches. Their final difference was just 0.00022, favoring the fixed opponents. The registered comparison still uses the self-play ensemble and logistic regression on unseen wheels.

Across the 924 paired updates the independent CPU replay matched the eight recorded metrics within 1.8 × 10⁻¹⁵ and the derivatives with respect to raw scores within 1.4 × 10⁻¹⁷. Both follow-ups saw the same batch order for each seed. The SHA-256 of the training record is `a0257e5d1542c9238f28079f2cd4071783e90d79377935f55405cb4e438fcdb4`.

## Publish forecasts first

After fitting all players, run these commands using the folders above and a fresh `PREDICTIONS` directory. The [prediction runner](../src/nanollm/workshop/sign_players.py) accepts the question archive, training receipt, model and adapters. Its inputs exclude the later force measurements.

```sh
sign_fit=$(python -c 'import hashlib, pathlib; print(hashlib.sha256(pathlib.Path("reports/sign-fit.json").read_bytes()).hexdigest())')
for phase in predict repeat verify
do
    python scripts/workshop/sign_players.py "$phase" --plan "$sign_plan" --fit "$sign_fit" \
        --checkpoints "$CHECKPOINTS" --models "$MODELS" --output "$PREDICTIONS"
done
```

Use `record` before `verify` to create the prediction files. Each traversal has 784 contexts, 19 sets of weights, eight markers per context and two scores per marker. The base model supplies the same 16 scores to both roles. The reverse traversal changes both the block order and the order in which the weights are loaded. We require all **238,336 scores** and the frozen prefixes to match.

The [probability reader](../src/atompile/sign_choices.py) puts each vector back in physical order before averaging probabilities across views and seeds. The JSON preview rounds probabilities to 11 decimal places. The grader will recover unrounded probabilities from the raw binary32 logits stored in the accompanying archive. It will score only the 196 new wheels.

### What do the players expect?

Both Spark traversals matched all **238,336** [raw scores](../reports/sign-readouts.json.gz). The [forecast file](../reports/sign-predictions.json) covers 1,568 signed tests. We checked that all 17 forecasters and 12 inspectors could submit their choices through the example using the checkout and both published 1.0 packages.

| Method | Mean predicted probability of a pass | Signs at or above 50% | Calls differing from self-play |
| --- | ---: | ---: | ---: |
| Spring band | 42.54% | 667 | 60 |
| Fitted logistic model | 49.12% | 920 | 239 |
| Base GPT-OSS-120B | 39.33% | 300 | 607 |
| Supervised | 36.49% | 554 | 137 |
| Fixed opponents | 43.12% | 705 | 14 |
| Self-play | 42.54% | 691 | 0 |

The 50% cutoff just illustrates where the methods disagree. The primary score uses probabilities. Self-play and the fitted logistic model nominate different top wheels at every mass. Even on the lightest group, their choices differ. Self-play favors 8, 10, 18 and 19, while the logistic model favors 10, 12, 18 and 19.

The self-play inspector assigns the largest weight to **3–7 positive on 195 of 196 wheels**. On average it puts 35.2% of its probability on its favorite sign. We can check how much the remaining variation contributes by comparing its distribution with one shared across wheels. This follow-up was motivated by the forecasts alone. The measurements stayed sealed until the [Cut Walk choices](cut-walk.md) were also recorded.

SHA-256 of the forecast file is `c926c6e1cfcf9a0754d6760310472eb1bcee1f7c38a9077e706b009d42f50c92`.

### Does each wheel need a different inspector?

The favorite barely changes. But an inspector makes a distribution over all eight loads, so it can respond to a drawing while keeping the same favorite. In the [frozen weights](../reports/inspector-focus-plan.json), the mean share on 3–7 positive is 17.80% after supervision, 32.51% with fixed opponents and 35.19% after self-play.

This [diagnostic](../configs/inspector-focus.json) came after the forecasts and before opening the measurements. Hold the self-play forecaster fixed. Give the inspector the squared error it finds. A larger number means it found more error. Compare five ways to distribute a single check.

- **Always 3–7 positive** and **always take the favorite** differ on one wheel. Their average payoffs must be within 1/196 because the squared error is between zero and one.
- **Use one distribution everywhere.** Average all 196 vectors before choosing a load.
- **Share weights at equal mass.** Average only over wheels in the same mass group. This has the same expected payoff as randomly reassigning complete inspector vectors within each group, including assignments to the original wheel.
- **Use each wheel’s own weights.** Subtract the equal-mass average payoff from this one. This is the diagnostic of interest. It measures how well a wheel’s particular weights line up with its errors.

On average, 6.93% of the probability would have to move to match the mean vector at the same mass. This is half the sum of absolute changes, averaged over wheels. It also bounds the absolute payoff difference, even if the inspector shifted every bit of that weight from an error of zero to one. The [reader](../scripts/workshop/inspector_focus.py) checks the comparison by pairing each wheel with every inspector at its mass.

```sh
python scripts/workshop/inspector_focus.py plan
focus=36b02872ae83230195e7bb0db6bb3f826e8ef6edb004821aac84396e1ee57cd2
python scripts/workshop/inspector_focus.py grade --plan "$focus" --results "$EIGHT_SIGNS"
```

Use the SHA-256 of the completed `reports/eight-signs.json` for `EIGHT_SIGNS`. Add `--write` only to create a missing report.

## Which predictions held up?

**Logistic regression won the [registered comparison](../reports/eight-signs.json).** The Brier difference for self-play minus logistic was **+0.052581**. Self-play did better on 18 wheels and worse on 178. The simpler fit had lower error at every mass. These are the 196 remaining wheels in this set. The same paths recur, so treat the counts as a comparison across this collection.

| Method | Brier score ↓ | Errors at 50% | Predicted pass rate |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.116451 | 187 | 49.12% |
| Fixed opponents | 0.165241 | 380 | 43.12% |
| Self-play | 0.169032 | 394 | 42.54% |
| Soft spring band | 0.177316 | 418 | 41.50% |
| Supervised | 0.212987 | 529 | 36.49% |
| Historical frequency | 0.217713 | 501 | 69.74% |
| Hard spring band | 0.266582 | 418 | 42.54% |
| Base GPT-OSS-120B | 0.305063 | 899 | 39.33% |

The true pass rate was **68.05%** (1,067 of 1,568). Training made a substantial difference relative to the base model. Against a fixed opponent the three seeds scored 0.175096, 0.157060 and 0.164999. After self-play the same seeds scored 0.178794, 0.158664 and 0.171172. All three moved in the wrong direction on this measure.

### Where did the forecaster go wrong?

Only one wheel passed on diameter 2–6 in each direction. Self-play made just two classification mistakes there. Across diameter 3–7 it made **240**. In the positive direction 135 of 196 passed, while the mean predicted probability was 23.13%. In the negative direction 164 passed and the mean prediction was 37.37%.

The inspector learned to direct attention to errors. Drawing a sign from its distribution raised mean squared error from 0.169032 under uniform sampling to **0.232005**. Always choosing its largest weight reached 0.392954. An inspector with all the answers could reach 0.513386. The [inspector comparison](../reports/inspector-focus.json) lets us separate a generally hard direction from a test chosen for one wheel.

### Did adapting the inspection help?

| How the inspector chooses | Mean squared error found ↑ |
| --- | ---: |
| Sample uniformly | 0.169032 |
| Use one average distribution for every wheel | 0.234172 |
| Average within each mass | 0.233481 |
| Use the distribution for this drawing | 0.232005 |
| Always take the favorite for this drawing | 0.392954 |
| Always challenge 3–7 positive | 0.395526 |

The primary difference was **−0.001475** for using the drawing’s own weights compared with the average at its mass. The effect was slightly positive on the 35 two-cut wheels. It was negative in the other three groups. We saw the same overall direction for the supervised and fixed-opponent inspectors. Most of the gain over uniform inspection came from learning where this forecaster usually makes mistakes.

The last two rows ask a different question about picking one sign deterministically. Switching away from 3–7 positive on just one wheel cost the self-play inspector 0.002572 on average. A new family of gears could have a different hard direction.

### Did the best forecaster find the best wheel?

In the five fresh one-cut drawings, ranking by the sum of the eight probabilities put the only success, `one-02`, **last for logistic regression**. The three trained ensembles and the smallest estimated peak twist each put it second. The earlier [All Cuts ranking](all-cuts.md#which-cuts-worked) included the original sixth drawing and used a different score. It found `one-02` fourth with self-play.

All methods topped out at six passes in the 79 fresh wheels under budget. A single success in the heavier group gives little evidence about how well these rankings transfer to other machines.

## Check the probability scores

Once both the [predictions](../src/atompile/sign_choices.py) and [new measurements](all-cuts.md) are fixed, the [scorer](../src/atompile/sign_results.py) verifies all nominations, digests, torque signs, masses and input estimates. Set `PICKS` and `FORCES` to the SHA-256 digests of `reports/sign-predictions.json` and `reports/all-cuts.json`. Leave `sign_plan` at the earlier digest.

```sh
python scripts/workshop/sign_players.py check --plan "$sign_plan" --picks "$PICKS"
python scripts/workshop/sign_results.py check --plan "$sign_plan" --picks "$PICKS" --result "$FORCES"
python -m pytest -q tests/test_sign_results.py tests/test_sign_choices.py
```

Use `record` before `check` for a new result. The grading script reads all models and all signs. Primary error is the average difference **league minus logistic**, so a negative value favors self-play. For calibration, group by predicted probability in tenths with exact boundaries assigned to the higher bin, except that 1 belongs to the last bin.

For the inspection comparison, hold the self-play forecasts fixed. Compare uniform attention to the probabilities assigned by each inspector. Report mean squared error under that distribution, with a half-uniform mixture, and at the single most likely sign. An inspector wants to find the hardest test, so larger values are better for it.

The separate shortlist comparison allocates one or four force tests **per mass class**. Rank by the sum of the eight pass probabilities. This is the expected number of passes even if they are correlated. It is not the probability of passing all eight. Use the same alphabetical tie rule for all lists. Compare with the lowest unrounded spring peak and a list chosen from the actual outcomes.

## Try Eight Signs

From the checkout root use Python 3.11 or later. The [practice extension](../examples/benchmark/predict_signs.py) uses only the standard library and the released AtomBench utilities. You can export both tasks before any of the 196 wheels has an answer key. Give a competitor only the files for its role. Keep the checkout out of its workspace.

```sh
export PYTHONPATH=src
python examples/benchmark/predict_signs.py show forecaster 0
python examples/benchmark/predict_signs.py export forecaster forecast-input
python examples/benchmark/predict_signs.py export inspector inspection-input
```

Each folder contains 88 labelled historical examples in `practice.jsonl` and 784 questions in `questions.jsonl`. Use one line per question ID. Answer the eight signs **in the displayed order**, which changes between presentations. Both roles receive the same physical inputs. A model that uses its own probability estimates can answer directly. Our trained players instead read the relative scores of the digits 0 and 1 and use the [fitted play rules](../src/atompile/sign_review.py).

- **Forecaster.** Submit eight pass probabilities. An example response with equal odds is `{"id":"sign-forecaster-000-0","probabilities":[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]}`.
- **Inspector.** Submit eight nonnegative weights summing to one within 10⁻⁹. Small rounding errors are normalized. To challenge just the second load, submit `{"id":"sign-inspector-000-0","weights":[0,1,0,0,0,0,0,0]}`. The fixed opponent is the self-play forecast. You receive its squared error at the challenged load or the weighted average for a distribution.

The grader restores the physical order and averages a wheel’s four presentations before scoring. Lower mean squared error wins for a forecaster. Higher weighted error wins for an inspector. Missing, repeated or invalid answers for any presentation cost the full wheel. A forecaster incurs error one on all eight signs. An inspector receives zero on that wheel. Neither can remove hard questions by omitting them. Unknown IDs and unreadable lines are counted separately. Each submission can use at most 4 MiB, 4,096 lines and 4,096 bytes per line.

The source checkout and the two [1.0.0 releases](release-1.0.md) of the grader utilities produced identical question files on the Spark.

| Role | Bytes | SHA-256 of questions.jsonl |
| --- | ---: | --- |
| Forecaster | 406,896 | `6953d19f1d4753781d7c2a5224426f478967333d5bb80d30953c06af46ae1924` |
| Inspector | 462,560 | `a187b46a8001b6fe9d759e4765ed590a6dd828ee47da309893a41931e0ef29c0` |

Use the pinned [force results](all-cuts.md) in this checkout. The following commands compare your answers with the original submissions. Replace `mine.jsonl` with your own file for that role.

```sh
play=examples/benchmark/predict_signs.py
python "$play" verify
python "$play" replay forecaster logistic
python "$play" replay inspector league
python "$play" score forecaster mine.jsonl
```

The Spark recovered the same scores for all 17 forecasters and 12 inspectors with the source checkout, 1.0.0 wheel and 1.0.0 AtomBench archive. This practice extension leaves the original events unchanged.

## Use the Balanced Cuts tables

The [table reader](../src/atompile/balanced_cuts.py) shares its wheel identifiers with [All Cuts](all-cuts.md#play-a-search-budget). Get [Balanced Cuts](https://huggingface.co/datasets/nicktitterton/atompile/tree/balanced-cuts) with `python scripts/download_experiments.py balanced-cuts`. Set `DATA` to `artifacts/experiments/balanced-cuts` and `DATA_SHA` to `872a5cce8a6b2d49b952bbbdb3b9dd879c0b3be1e48e820f6e0a66b9521e339d`.

- Use `training/train` for 88 historical wheel and torque combinations. The 11 original Four Cuts nominations are included here.
- Use `inputs/test` for 196 new wheels and `questions/forecaster` or `questions/inspector` for the model-facing requests. Each request contains only an identifier and text. All four orders of a wheel belong together.
- Open `loads/fresh` to grade after fixing the predictions. The 1,568 signed tests are grouped by wheel. Never count the 11 older nominations as new predictions.
- For model comparisons, `readouts/test` stores pairs of binary32 digit scores for the eight markers **in prompt order**. `decisions` stores a probability or inspection weight **in physical order** for each sign. The physical order is `04+ 04- 15+ 15- 26+ 26- 37+ 37-`.

`plans` includes results. Keep that table away from a competitor. The [independent replay](../src/atompile/cut_replay.py) reconstructs examples, refits the statistical control, checks both traversals and grades from the raw scores. The [standalone question exporter](../examples/benchmark/predict_signs.py) already works from the source checkout.

## Try the Sign Players

The [CPU reader](../src/atompile/sign_duel.py) and [inference script](../scripts/workshop/try_signs.py) support an indexed example and a new request. Get [Sign Players](https://huggingface.co/nicktitterton/nanollm/tree/sign-players) with `python scripts/download_experiments.py sign-players`. Set `MODEL` to `artifacts/experiments/sign-players` and `MODEL_SHA` to [`b5e1e5f94faa9934a80f6b6cd83c35f0d5b1cac73f5537225694f88087f91f17`](https://huggingface.co/nicktitterton/nanollm/blob/e94dd6860c847f2be3ff172eceaa5e694f32e013/manifest.json). To replay a recorded wheel, use either the model folder or the `inputs/test` and `readouts/test` splits from Balanced Cuts.

```sh
try=scripts/workshop/try_signs.py
python "$try" --folder "$MODEL" --model-sha256 "$MODEL_SHA" --index 96
python "$try" --archive "$DATA" --manifest "$DATA_SHA" --index 96
```

Indices run from 0 to 195. Choose `--policy base` for the unmodified model, `supervised` for the historical labels, `fixed` for a fixed opponent, or `league` for self-play. Omit `--seed` to average all three trained seeds. The base has no trained inspector.

For a new request supply the total pair mass in millidaltons, nominal torque in pN nm and eight positive spring estimates in millionths of a degree. For example, these **synthetic inputs** straddle the upper angle limit.

```json
{"mass_mDa":121998151,"nominal_pN_nm":1070,"estimate_udeg":[39800,40100,36820,37140,33500,33300,38250,37710]}
```

Save that as `wheel.json`. Use the original CUDA environment and checkpoint for live requests.

```sh
python "$try" --folder "$MODEL" --model-sha256 "$MODEL_SHA" \
    --live --checkpoints "$CHECKPOINTS" --request wheel.json
```

The signed order is always `04+ 04- 15+ 15- 26+ 26- 37+ 37-` in the response, including the four individual presentations. `forecaster.values` gives the estimated probability of passing each load. Their sum is an expected count of passes. The outcomes share the same wheel, so multiplying the eight probabilities does not give a reliable chance of a complete pass. `inspector.first` names the load assigned the most weight for a forecast error. It can differ from the least likely pass.

The input format accepts 875, 1,070 or 1,265 pN nm, pair masses from 100,000,000 to 149,999,999 mDa and estimates from 1,000 to 99,999 microdegrees. The held-out test covers only the middle torque and the four balanced mass groups. A model can accept inputs far outside the tested conditions.

[Torque Bids](torque-bids.md) uses the same players with a separate encoder check for seven new loads. The four familiar drawings each get one bid. The original Eight Signs interface keeps its three registered torque values.
