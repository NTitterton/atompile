# Which load will break the prediction?

When you cut two paths at once, the wheel can twist more than you would expect from either cut in isolation. [Four Cuts](four-cuts.md) already gives us a spring estimate of the response to eight loads on each of 207 balanced wheels. Eleven have a full force record. This leaves **196 wheels and 1,568 outcomes** to predict before we open their measurements.

We have two questions. Can a model estimate the chance that each test passes? Can a second model learn which test to question?

## The target

Take an unfamiliar wheel. Apply a torque of 1,070 pN nm along each of four diameters in both directions, one load at a time. The answer is **pass** only if a load settles without damage, the twist in that direction lies between 20 and 40 millidegrees inclusive, and the wheel recovers on release. A stopped or inconclusive solve gives zero credit. Keep it in the denominator. A missing record blocks scoring.

The [rules](../configs/eight-signs.json) fix one primary comparison. Compute the mean squared error of the predicted probabilities against those eight binary answers for each wheel, then average over the 196 wheels. This is the Brier score. A forecast of 0.9 costs 0.01 for a pass and 0.81 for a failure. Lower is better. Compare **GPT-OSS-120B after self-play** with a regularized logistic regression trained on exactly the same historical answers.

[All Cuts](all-cuts.md) tests the rankings fixed by an earlier experiment. Eight Signs uses the same new physical results to judge a different task. It cannot change that ranking experiment. We will publish all predictions before reading the force results on these 196 wheels.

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
