# Which other teeth matter when repairing a gear?

For an H16 follower driven by the S8 gear, pick one of 16 teeth and replace its cut with one of three alternatives. Mass stays fixed. The machine gets 128 starts under the same nominal brake of 925 pN nm. Keep the repair if its total number of successes increases. Otherwise keep the original. A repair can gain three starts and lose two. That counts as one extra start, and we retain both counts.

On [the original 128 drawings](launch-repair.md), a table indexed by position, old cut and new cut gained 425 starts. The three self-play designers working together gained 321. Did the table miss an important signal in the neighboring cuts? Can GPT-OSS-120B use the actual record of failed starts to improve the choice again?

## What the training data suggested

We used the [512 training drawings](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs/data/trials/train) from the first comparison. A row here represents a **whole drawing**. Each has an original and all 48 one-tooth edits. For development we assigned the 512 groups to eight folds in order, cycling from zero to seven. We fitted the estimates on seven folds and picked a repair on each drawing in the eighth. Each entry below combines the decisions for all eight held-out folds.

| Information used for an edit | Coefficients | Starts gained after fallback | Mean per drawing |
| --- | ---: | ---: | ---: |
| Original table | 192 | 1,509 | 2.947 |
| Single teeth | 48 | 1,520 | 2.969 |
| Single teeth and pairs one step apart | 192 | 1,753 | 3.424 |
| Single teeth and pairs six or seven steps apart | 336 | 1,425 | 2.783 |
| Single teeth and pairs one or two steps apart | 336 | 1,833 | 3.580 |
| Best edit known after all trials | — | 2,923 | 5.709 |

The last two fitted rules have the same number of terms. To see what the nearest pairs capture, take a change on tooth 0. Its affected pairs reach teeth 14, 15, 1 and 2, wrapping around the ring. The other cuts cancel. The fit describes an association between cut patterns and results. It cannot by itself tell us which contacts interact.

**These are development scores.** We compared several penalties and sets of neighbors on these same training folds. With penalties of 10, 150 and 900, the nearest two pairs gained 1,816, 1,823 and 1,833 starts respectively. Other explorations included three-tooth terms, predicted changes by start and individual regressions per action. The old transfer results were known before this study. Neither the training scores nor a repeat on the old 128 provides a fresh test.

## How to predict a repair

Write the four cuts as triples of signs, in order `+++`, `+--`, `-+-`, `--+`. The 16 triples give 48 terms. For each tooth and each of two distances clockwise, add all nine products with the tooth at that distance. Each pair of positions has its own coefficients. Fit a single score for a drawing. Predict the change from the score after a repair minus the score before. Reversing an edit has exactly the opposite predicted effect.

Use the **signed** change in the number of passing starts as the target, including failures that a fallback would undo. Minimize the sum of squared errors over 24,576 changes plus 900 times the sum of squared coefficients. There is no intercept. Round each coefficient to the nearest multiple of 10⁻⁸. Pick the edit with the greatest estimated gain, breaking ties by tooth then by new cut. The table instead averages nonnegative gains for each substitution.

## A new panel and a second designer

The [protocol](../configs/neighbor-repairs.json) fixes a further 512 drawings before any new measurements. Reject an unbalanced parent, a parent with any unbalanced alternative and any drawing within two substitutions of a rotation of an earlier drawing. Check against 6,656 original search words, 512 training drawings, 128 old evaluation drawings and all earlier acceptances. The radius-one neighborhoods of different groups then have no drawing in common, even under rotation.

1. Publish the ordered words. Measure only the originals, with an independent second traversal in reverse order. Record all 128 starting outcomes per drawing.
2. Fit three GPT-OSS-120B designers on the old 512 training groups. Give each training group the estimate from a fit **excluding its fold**. Use the same 17 queries and last-block adapters as [Launch Repair](launch-repair.md). For an edit, subtract its frozen digit logit from the trained logit. Apply a hyperbolic tangent to that difference. The final logit is twice the estimated gain plus this correction. Thus a designer can change each estimate by up to half a start. A lead of more than one start cannot be overturned.
3. Use four supervised epochs. The target distribution is the softmax of the 48 gains after fallback at temperature one. Continue from each supervised checkpoint for six epochs against a uniform tester and, separately, for six epochs of simultaneous self-play. Optimize the original eight-condition game and keep its regularization. The tester challenges one class of starts. No new measurements enter training.
4. Freeze all proposals before measuring any alternative. For new drawings, fit the geometric estimates once on all 512 original training groups. Combine the three designers in each arm by averaging log probabilities. Repeat with the next drawing’s starting outcomes in cyclic order, keeping the drawing itself fixed. Record what the correction alone would choose if we removed the prior from the final decision.
5. Estimate all 24,576 alternatives twice with the same 20 fs screen. Compare mean starts gained after fallback for **neighbors minus table** and **corrected self-play minus neighbors**. Also report signed gains before fallback and distinguish gains, losses and ties by drawing. Form paired percentile intervals from 10,000 bootstrap draws of whole drawings. The two comparisons share drawings. These intervals describe variation across drawings for the fitted players.

Retest each original, table choice, neighbor choice and corrected self-play choice with the finer contact estimates and full inertia at both 5 fs and 1.25 fs. Keep only starts that work at both intervals. On the **first four drawings in acceptance order**, repeat those tests using direct rigid contact integration. An identical proposed drawing needs only one measurement at each setting. Four drawings can show a disagreement with the estimator. They cannot establish the better design policy for the population.

Nothing in this follow-up changes the [1.0 benchmark](release-1.0.md). These simulations test one family of prescribed gears, loads and contact assumptions. They do not demonstrate manufacture, flexibility under load or a service lifetime.

## Did training change the picks?

The [new questions](../reports/neighbor-drawings.json) start with [53,807 successes in 65,536 trials](../reports/neighbor-initial.json) under the 20 fs estimate. All masks matched in a second traversal. The fits below use **only the earlier training set**. A column reports the number of the 512 training drawings for which the chosen edit differs from the nearest-pair rule, then the total starts gained if we keep only improvements. The rule by itself gained 1,833.

| Seed | Supervised | Uniform tester | Self-play |
| --- | ---: | ---: | ---: |
| 2731503 | 109 changes, +1,772 | 1 change, +1,833 | 1 change, +1,833 |
| 2731504 | 89 changes, +1,800 | 33 changes, +1,848 | 36 changes, +1,844 |
| 2731505 | 119 changes, +1,787 | 21 changes, +1,826 | 22 changes, +1,822 |

After reinforcement learning, **every designer chose fewer departures from the rule** than it had after supervision. One of the three self-play designers changed just one choice. All seeds still enter the ensemble. The corrected players trained on all 512 answers, including the ones in this table. Only the prior for each row was fitted outside its fold.

On the DGX Spark, the [training run](../reports/neighbor-fit.json) used the earlier frozen prefix and 331,776 trainable parameters per adapter. It took 348 seconds to fit the three seeds and their branches, excluding prefix creation. Peak tensor allocation was 7.92 GB. The CPU check covered 1,536 batches, 24,576 example presentations and 18,432 games including both tester types. It reproduced the logged batch averages with maximum absolute error below 10⁻¹⁵.

## What did the designers submit?

The [locked choices](../reports/neighbor-choices.json) include both copies of the task. All drawings kept their actual cut patterns. For the second copy, each received the next drawing’s report of successful and failed starts. The first two columns count disagreements with the same geometric rule across the 512 drawings. The last column compares the two choices for the same drawing. Each designer combines the same three seeds.

| Designer | Original report vs. rule | Shifted report vs. rule | Changed with report |
| --- | ---: | ---: | ---: |
| Supervised correction | 105 | 107 | 41 |
| Correction with a uniform tester | 16 | 14 | 19 |
| Self-play correction | 20 | 13 | 18 |
| Self-play correction by itself | 508 | 509 | 447 |
| Earlier self-play designer | 448 | 445 | 131 |

The table and nearest-pair rule differed on 388 drawings. The corrected self-play ensemble followed the rule on **492 of 512**. It could improve the primary comparison only on the other 20. Two passes through GPT-OSS-120B with the two prompt sets in opposite order reproduced the same [scores](../reports/neighbor-choices.json.gz). We saved 1,302,528 logits per combined pass. The finer simulations require 1,430 distinct drawings including the originals. These counts describe the proposals before scoring.

## Reproduce the experiment

Use a source checkout for this study. The [training-only program](../scripts/workshop/tooth_neighbors.py) fits on the compressed [original training records](../reports/launch-training.json.gz). Optionally, pass `--train-parquet` and the path to the [single public training table](https://huggingface.co/datasets/nicktitterton/atompile/resolve/start-repairs/data/trials/train/trials-train.parquet) to check every action and signed target a second way. The [fit report](../reports/tooth-neighbors.json) includes all four sets of coefficients. Read the weights as integers scaled by 10⁸.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/workshop/tooth_neighbors.py verify
```

To try a new word without a model or simulator, use this example. The first character describes tooth 0. The rule assumes the parent and all its alternatives meet the balance and geometry requirements. It gives a signed estimate. Testing the actual change remains necessary.

```py
import json
from pathlib import Path
from atompile import launch_repair as game, tooth_neighbors as rule

coefficients = json.loads(Path("reports/tooth-neighbors.json").read_text())["weights"]
model = rule.Prior(rule.LOCAL, tuple(coefficients["neighbors"]))
word = "0123" * 4
gain = model.scores([word])[0]
choice = int(gain.argmax())
print(game.action(word, choice), game.edits(word)[1 + choice], gain[choice] / rule.SCALE)
```

### Separate the three kinds of measurement

Use the [native build](../AGENTS.md#checks) and [original training instructions](launch-repair.md) for the contact fields, cached prefix, base checkpoint and first set of models. Give each new run a fresh location. Store each published JSON file and its digest before opening the next phase. The examples below compute the SHA-256 values from a checked-out revision. Verify the Git revision first. The scripts bind the files in a run together but cannot prove the order in which someone produced the files.

```sh
neighbor_digest() { python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }
trial=scripts/workshop/neighbor_trials.py
fit=scripts/workshop/neighbor_fit.py
play=scripts/workshop/neighbor_players.py
steps=scripts/workshop/neighbor_steps.py
direct=scripts/workshop/neighbor_contacts.py
tokens=$(neighbor_digest reports/launch-tokens.json)
```

* Run `python "$trial" validate` to reconstruct the split. Use `draw` instead to record it once. Set `plan=$(neighbor_digest reports/neighbor-drawings.json)`. For the original masks, use `measure` then `repeat` with `--split initial --plan "$plan" --fields "$FIELDS" --root "$RUNS/trials"`. Use the resulting `initial=$(neighbor_digest reports/neighbor-initial.json)` after recording and verifying.
* Run the GPU training and submit the complete logits and choices as below. Only after the submission, use the same measurement commands again with `--split alternatives` in place of `--split initial` and add `--picks "$picks"`. There are 64 blocks of eight drafts. Each contains 8 starting reports or 384 proposed drawings.
* For the finer contact estimate use `python "$steps" measure --picks "$picks" --fields "$FIELDS" --root "$RUNS/steps"`. For the direct test use `python "$direct" measure --picks "$picks" --root "$RUNS/direct"`. Each command takes the same arguments for `repeat`. These measurements require only the locked proposals. Direct integration rebuilds the atoms, recomputes contacts during motion and does not consult either estimate.

For measurements, use `record` then `verify` with the same root and submission arguments and omit `--fields`. For fine estimates also supply `--grade` with the SHA-256 of `reports/neighbor-results.json`, and for direct integrations supply `--refinement` with the SHA-256 of `reports/neighbor-steps.json`. Recording creates new reports in a checkout without those outputs. Use `check` for the published archive. The two traversals use separate subdirectories on the same Spark.

### Fit and submit the players

Use the [separate CUDA environment](../AGENTS.md#checks). Set `PREFIX` to the Launch Repair training cache, `ORIGINAL` to its models, `CK` to the base checkpoint parent and `RUNS` to a fresh directory. Each phase scores the same 48 legal changes. The [CPU audit](../src/nanollm/workshop/neighbor_loss.py) uses the saved logits immediately before each update to reconstruct the losses, expected rewards and penalties. It checks the common supervised initialization for both games and the tester’s initial condition probabilities.

```sh
python "$fit" --fit --tokens "$tokens" --checkpoints "$CK" --cache "$PREFIX" --output "$RUNS/models"
for stage in record verify; do
  python "$fit" "--$stage" --tokens "$tokens" --checkpoints "$CK" --output "$RUNS/models"
done

fitted=$(neighbor_digest reports/neighbor-fit.json)
run_neighbor_player() {
  python "$play" "$@" --plan "$plan" --observed "$initial" --fit "$fitted" --checkpoints "$CK"
}
run_neighbor_player tokens
for pass in first second; do
  if [ "$pass" = first ]; then modes="observed swapped"; else modes="swapped observed"; fi
  for mode in $modes; do
    run_neighbor_player predict --case "$mode" --reference "$ORIGINAL" --models "$RUNS/models" --output "$RUNS/$pass"
  done
done
for stage in record verify; do
  run_neighbor_player "$stage" --output "$RUNS/first" --repeat "$RUNS/second"
done
picks=$(neighbor_digest reports/neighbor-choices.json)
python "$play" check --picks "$picks"
```

The [readout](../src/atompile/neighbor_actions.py) records the base checkpoint, nine original and nine new designers, and six testers. It also computes ensembles and a diagnostic with just the correction. All receive their own observed or shifted prompt in the same batch positions. The table and geometric estimates ignore the pass report. For the reporting interval we resample drafts with replacement and take the 250th and 9,750th of 10,000 ordered paired means. We show the shifted feedback as a diagnostic. Neighboring shifted prompts reuse other drawings’ reports.

### Score after both measurement passes

```sh
answers=$(neighbor_digest reports/neighbor-alternatives.json)
python scripts/workshop/neighbor_results.py verify --picks "$picks" --measurements "$answers"
```

The [scorer](../src/atompile/neighbor_results.py) rebuilds the estimates from the original labels and the decisions from float32 scores. It checks the words, order, masks and reported gains. It needs neither model weights nor native kernels. Use `record` for a new run. The finer checks keep the proposals unchanged and report decisions to accept or reject each edit again after the new measurement.
