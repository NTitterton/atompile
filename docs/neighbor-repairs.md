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

## Why did the trained players make so few changes?

A correction can overturn a lead of at most one estimated start. Only 32 of 512 drawings force the first choice even under that bound. A total of 2,517 actions, including the rule’s 512 choices, lie within one start of their drawing’s best estimate. The [diagnostic](../configs/repair-centering.json) below came after we saw the submitted choices and the spread of scores. New simulations were in progress. We had not inspected the alternative outcomes.

Consider two equally spaced sets of residual logits for two repairs. With values of 5 and 6, the hyperbolic tangent gives 0.99991 and 0.99999. With values of −0.5 and 0.5 it gives −0.46 and 0.46. A common shift can almost erase a preference before we add it to the fitted rule. To isolate this effect, subtract each seed’s mean across the 48 legal edits for a given drawing **before** applying the hyperbolic tangent. Keep the same weights, scores, reports, limits, aggregation and order of actions.

We count a correction as near its limit when its absolute value exceeds 0.99. Each row below uses 24,576 logits from a self-play designer with the observed reports.

| Seed | Mean raw correction | Near limit as trained | Near limit after centering |
| --- | ---: | ---: | ---: |
| 2731503 | −4.153 | 21,636 | 1,000 |
| 2731504 | +2.351 | 9,552 | 522 |
| 2731505 | +3.461 | 17,558 | 2,087 |

The [second set of choices](../reports/repair-centering-choices.json) differed from the original self-play ensemble on 69 drawings. It departed from the nearest-pair estimate on 76, compared with 20 for the original. Counting more departures alone cannot tell us if they helped. Keep all original comparisons and the three main proposals used for refinement. Evaluate centering separately at 20 fs. As a ceiling, report what perfect hindsight could achieve among actions within one estimated start of the best.

To reproduce these choices from the frozen logits, training fit and question records, use `python scripts/workshop/repair_centering.py validate`. After scoring the main experiment, use the following commands with a verified checkout. For a fresh comparison, use `submit` before `validate`, then `record` before `verify`.

```sh
file_sha() { python -c 'from pathlib import Path; import sys; from atompile.fetch import digest; print(digest(Path(sys.argv[1])))' "$1"; }
python scripts/workshop/repair_centering.py verify \
  --proposals "$(file_sha reports/repair-centering-choices.json)" \
  --reference "$(file_sha reports/neighbor-results.json)"
```

## Did nearby teeth improve the repair?

**Yes. The rule fitted to nearby cuts recovered 313 more starts than the original table.** Adding a correction from the GPT-OSS-120B self-play ensemble recovered three more. On these drawings the second difference is too small to distinguish from variation across drafts.

At 20 fs, the 512 initial drafts passed 53,807 of 65,536 starts. Each player submitted one edit per draft before learning any alternative outcomes. Here, better, tied and worse compare that edit with the unedited drawing. The last two columns count the total extra starts if we install every edit, then if we keep only improvements.

| Designer | Better | Tied | Worse | Install all | Keep improvements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen GPT-OSS-120B | 224 | 67 | 221 | 147 | 738 |
| Earlier self-play | 275 | 47 | 190 | 596 | 1,122 |
| Training table | 386 | 44 | 82 | 1,405 | 1,606 |
| Single positions | 386 | 43 | 83 | 1,418 | 1,630 |
| Positions six and seven away | 359 | 55 | 98 | 1,268 | 1,519 |
| Adjacent pairs | 417 | 33 | 62 | 1,767 | 1,890 |
| Pairs one and two positions away | 421 | 30 | 61 | 1,796 | 1,919 |
| Pairs and supervision | 417 | 29 | 66 | 1,755 | 1,880 |
| Pairs and a uniform tester | 424 | 28 | 60 | 1,805 | 1,919 |
| Pairs and self-play | 423 | 28 | 61 | 1,802 | 1,922 |
| Self-play correction alone | 216 | 65 | 231 | −80 | 625 |
| Best of all 48 in hindsight | 509 | 2 | 1 | 3,085 | 3,087 |

The [full report](../reports/neighbor-results.json) includes every seed. The [individual decisions](../reports/neighbor-results.json.gz) retain the draft, action, resulting word and outcomes by starting condition. Two passes on the Spark reproduced all 3,145,728 [alternative launches](../reports/neighbor-alternatives.json) after reversing the order. These are estimates from a rigid, short-duration launch screen.

### How much of the improvement came from each part?

- **Nearby pairs versus the table.** The pair estimate did better on 202 drafts, tied on 200 and did worse on 110 after rejecting bad edits. Its advantage was 0.611 starts per draft with a paired 95% interval of 0.404 to 0.822. Installing every submitted edit would have left an advantage of 391 starts.
- **Self-play correction versus nearby pairs.** There were nine wins, 497 ties and six losses. The mean advantage was 0.006 starts, interval −0.031 to 0.041. Omitting one draft at a time could change the sign. Against training with a uniform tester it gained three starts, with just two wins and one loss.
- **Information in the failures.** Replacing each report with the next draft’s changed all 512 inputs but only 18 self-play decisions. Those proposals gained 1,929 starts. The real reports gained seven fewer, a difference of −0.014 per draft with interval −0.061 to 0.029. Neither this test nor the earlier designer’s 1,122 versus 1,149 demonstrates an advantage for the real reports here.

The testers found difficult conditions. For each of the three corrected players, the tester’s chosen condition gave a mean payoff between 0.938 and 0.942, below the 0.993 to 0.998 range under uniform sampling. All three testers picked only prescribed-speed conditions. The reward can decline when a condition gains fewer starts than others, even when the gear passes that condition. This is a limitation of the game as a way to elicit specific failure cases.

### What did a net gain hide?

The combined self-play policy kept 423 repairs. Of those, **397 also broke a previously working start**. The 1,922 additional passes came from 3,181 recoveries and 1,259 losses. Torque-controlled starts accounted for 1,856 of the net improvement. The same policy found a best improving move on 128 drafts.

In hindsight, 509 drafts had some improvement available and 212 had multiple best edits. The best of 48 choices would have gained 3,087 starts in total. Nearby pairs found 62.2% of that gain. Uniform random choices have an expected gain of 713.15 starts with fallback, averaged over the complete set of 24,576 alternatives. The hindsight rule can see those measurements. A prospective designer sees only the unedited gear’s report.

## Which repairs worked at both shorter steps?

Nearby pairs gained **340 more starts than the table**. The correction from self-play finished 18 starts behind the geometric estimate alone. Its small lead on the fast screen changed sign at both shorter timesteps. Each column uses the same submitted moves and re-evaluates whether to keep each one.

| Measurement | Initial passes | Table gain | Pair gain | Pair and self-play gain |
| --- | ---: | ---: | ---: | ---: |
| 20 fs | 53,807 | 1,606 | 1,919 | 1,922 |
| 5 fs | 53,802 | 1,638 | 1,908 | 1,897 |
| 1.25 fs | 53,736 | 1,655 | 1,999 | 1,983 |
| Each start must pass at both shorter steps | 52,949 | 1,787 | 2,127 | 2,109 |

A larger gain in the last row can come from more failures on the initial gears. For a fixed set of 1,430 words, the two shorter steps gave 153,028 and 153,032 successful starts. Those totals differ by just four. Yet **3,992 of 183,040 individual starts** changed status. Only 151,034 worked at both steps.

On the intersection, the mean advantage of nearby pairs over the table was 0.664 starts per drawing, paired 95% interval 0.438 to 0.898. The self-play correction’s difference from nearby pairs was −0.035, interval −0.098 to 0.020. Of its 423 earlier improvements, 373 improved again, 17 tied and 33 lost starts on balance. Another 54 edits became improvements.

The [refinement report](../reports/neighbor-steps.json) includes the [two sets of masks](../reports/neighbor-steps.json.gz). For each of 366,080 estimates the reverse pass matched. This comparison changed both the field resolution and the inertia calculation relative to 20 fs. It tests estimated contact fields. The direct forces on four initial drafts are a separate check.

## Did direct forces change the decision?

**The two ways of computing contact gave exactly the same total, 1,169 successful starts out of 1,408. They disagreed on 44 individual starts.** The field estimate missed 22 passes and counted 22 extra. Using it to decide whether to install the table’s repair would change two of four decisions.

The first four questions in the file gave us 11 distinct drawings including the originals. In both tests a start had to pass at 5 fs and 1.25 fs. Each arrow below goes from the estimated change in passes to the change when we recompute contacts from the atoms at every step. The final columns count individual changes under direct integration for the repair chosen by both the nearby-pair estimate and the corrected self-play ensemble.

| Question | Initial direct passes | Table | Pairs and self-play | New passes | Lost passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 000 | 102 | +1 → −3 | +5 → +8 | 10 | 2 |
| 001 | 108 | −1 → −1 | +3 → +4 | 4 | 0 |
| 002 | 101 | −1 → +5 | +8 → +10 | 13 | 3 |
| 003 | 103 | +7 → +7 | +7 → +7 | 10 | 3 |

After rejecting losses the table gained 12 starts. The other two players chose the **same four moves**, gaining 29 each. There is no comparison here between using the model and using the rule alone. Of the 29 extra passes, 28 came under torque control. Only question 001 improved without sacrificing a working start.

The [report](../reports/neighbor-contacts.json) includes the exact starts and torque comparisons. We repeated all [2,816 integrations](../reports/neighbor-contacts.json.gz) on the Spark, with 953,568,000 time steps in each pass. The results matched. Even within direct integration, 38 starts changed status between the two time steps. The 11 selected drawings share the same drive, installation and rigid-rotor approximation. These spot checks do not estimate error across the full panel.

## Did removing the common offset help?

Changing only the final readout made more choices differ. It did not improve the observed count of passing starts for any ensemble. The [diagnostic](../reports/repair-centering.json) uses the original 20 fs grid only. These are additional starts retained after rejecting unhelpful submissions.

| Correction after training | Original readout | Subtract mean | Subtract mean with shifted reports |
| --- | ---: | ---: | ---: |
| Supervised | 1,880 | 1,874 | 1,868 |
| Uniform tester | 1,919 | 1,892 | 1,889 |
| Self-play | 1,922 | 1,900 | 1,897 |

The self-play ensemble changed 69 choices. Compared with its original readout, it gained on 22 drafts, tied on 457 and lost on 33. Its mean difference was −0.043 starts with a paired 95% interval of −0.113 to 0.027. Combining the right report with the centered scores gained three more starts than using the shifted report. We saw no clear advantage from either change.

The one-start restriction still left room for improvement. Perfect hindsight among the 2,517 eligible edits would have given **2,668 starts**, 749 more than the geometric rule and 419 below the unrestricted ceiling. This is an optimistic bound on the allowed set. It assumes a player can identify the best of the remaining edits.

[Three Repairs](three-repairs.md) asks a separate question. It subtracts the offset during training, evaluates on new drafts and lets each player try three times. Its protocol was already fixed before we read the grades above.

**Audit of ties.** The first diagnostic used the earliest maximum after fallback for its hindsight row. The main study [breaks ties](../src/atompile/launch_repair.py) on signed gain, worst condition, reserve and index, in that order. On 120 drafts these rules selected different endpoints. On three of them even the signed result differed. Both gave 3,087 starts with fallback. The [diagnostic grader](../src/atompile/repair_diagnostic.py) keeps the first-maximum totals for comparison and reconstructs the main hindsight row. All submitted actions, reported gains and training inputs stayed fixed. Use the command above for scoring. The original diagnostic source remains frozen because it also defines the exact readout for the next experiment.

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

## Play the 512 follow-up questions

Use this [standard-library example](../examples/benchmark/neighbor_play.py) from the root of the current checkout. The extra questions use the same [AtomBench Launch rules](atombench-transfer.md#launch) as the 128 earlier questions. They form a separate test with new drawings and new IDs. They do not change the frozen 1.0.0 board.

```sh
play_repairs() { PYTHONPATH=src python examples/benchmark/neighbor_play.py "$@"; }
play_repairs show 0
play_repairs export new-repairs
play_repairs replay neighbors
play_repairs replay corrected-league
play_repairs replay corrected-league --swapped
play_repairs verify
```

Give your model only `new-repairs/questions.jsonl` in a separate directory. There are 512 rows, from `neighbor.000` to `neighbor.511`. The file is 429,568 bytes with SHA-256 `0eb88469134349084da6618be2ee0afebf321fef68d84a5803f7073680ebe307`. Each question ends with instructions to reply with a single move. The trained adapters use 17 queries instead. They receive the same cut pattern and starting outcomes.

Save one line like `{"id":"neighbor.000","move":2}` per question in `answers.jsonl`. Number the edits from 0 through 47 in tooth order, then increasing new digit, skipping the old digit. Use `play_repairs score answers.jsonl`. Missing replies stay in the denominator. Inspect both the net gain after rejecting bad edits and the number of lost starts.

Verification checks every recorded decision against the original [scoring rules](../src/atombench/launch.py), including both report conditions and a hindsight ceiling. The Spark reproduced 86 rows of scores from source and with each published 1.0.0 grader, using Python’s standard library. The checkout supplies the extra question files and example in all three runs.

## Play a recorded repair

Get the [public neighbor-repairs tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/neighbor-repairs) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py neighbor-repairs
export MANIFEST=b9a84a92f497d23c04626875aebe890eb90cde22d3419e672720fc32a5e9d1c2
```

Use a source checkout for the [reader](../src/atompile/neighbor_games.py) and the [exporter](../scripts/workshop/pack_neighbors.py).

Each request includes a draft and the measured pass flags before repair. Read just the request when asking a player to submit an action. IDs 656 through 1,167 follow the 656 earlier drawings. Reader indices start at zero. Move `j` changes tooth `j // 3`. Take item `j % 3` from the sorted list of unused cuts. For instance, a tooth already cut to 1 allows 0, 2 and 3, so action 1 on the first tooth changes 1 to 2.

```py
import os
from atompile import neighbor_games as ng

db = ng.evidence(sha256=os.environ["MANIFEST"])
print(ng.ask(db, 0)["prompt"])
job = next(ng.games(db))
move = job.play(1)
print(move["word"], move["change"], move["accepted"])
print("New passes", move["gained_codes"], "new failures", move["lost_codes"])
print(job.payoff().shape)  # 48 repairs by 8 opposing start conditions
```

The signed change counts new passes minus new failures. The installed drawing changes only if the difference is positive. A payoff matrix gives the adversarial training objective for that drawing. To score a list of 512 integer choices in request order, use `ng.submit(db, choices)`. Check `raw` for the signed total, `gain` for gains after fallback and `accepted_losses` for lost starts in accepted changes. Use `ng.replay(db)` on the full edition to check all three levels of measurement from the tables.

## Try the corrected designer

Download the [12 GPT-OSS-120B adapters and saved scores](https://huggingface.co/nicktitterton/nanollm/tree/neighbor-players). Use the [tables above](#play-a-recorded-repair) to replay the saved decisions without running the model.

```sh
python scripts/download_experiments.py neighbor-players
export MODEL=6ec4c3a61d940fced31a461b7d5ecf714d7f2682cfd3b75a0b9a7dfc1b583d81
```

The CPU reader uses three tables. It reads requests, the 336 fitted coefficients and decisions under the selected feedback. It never reads the new outcomes. The tester and the designer act together. For a self-play seed, the tester names a condition without seeing which edit its partner chose.

```sh
reader=scripts/workshop/try_neighbor.py
python "$reader" --manifest "$MANIFEST" --index 0 --policy league --seed 2731503
python "$reader" --manifest "$MANIFEST" --index 0 --policy ensemble
python "$reader" --manifest "$MANIFEST" --index 0 --policy ensemble --swapped
```

The [decoder](../src/atompile/neighbor_policy.py) gives the chosen edit and the rule’s highest estimate before adding the correction. The five signed terms in `terms` explain the estimate for the chosen change. They are the single tooth and its four pairs. They sum to that edit’s entry in `estimated_changes`. The ensemble’s scores additionally depend on all three neural corrections and their normalization. A score is unsuitable as a forecast of torque.

For a new drawing, use the [GPU environment](../AGENTS.md#checks) with the frozen base checkpoint and exported adapters. Supply exactly `draft` and `passed` as in the [synthetic example](launch-repair.md#choose-one-tooth-with-a-trained-player). The first is a string of 16 digits. The second can be a list of 128 Booleans or a string of 32 lowercase hexadecimal digits. Start zero is the least significant bit of the rightmost digit. The single-request path can round differently from the 16-request batches used in the original comparison.

```sh
python "$reader" --live --policy ensemble --request request.json \
  --checkpoints "$CK" --model-sha256 "$MODEL"
```

### Rebuild and check both archives

After recording all grades, start with fresh output paths. Run the [data exporter](../scripts/workshop/pack_neighbors.py) and use the SHA-256 it prints for `MANIFEST`. The [weight exporter](../scripts/workshop/export_neighbor_players.py) writes a separate manifest whose digest is `MODEL`. In the build step `picks` is the digest of the original submissions. Run the last command twice, first with `--record` to create the comparison and then with `--verify`. In a checkout containing the published receipts, use only the two audits with `--verify` and the final verification.

```sh
data=scripts/workshop/pack_neighbors.py
weights=scripts/workshop/export_neighbor_players.py
python "$data" build
python "$data" audit --sha256 "$MANIFEST"
python "$weights" build --models "$RUNS/models" --predictions "$RUNS/first" \
  --manifest "$MANIFEST" --seal "$picks"
python "$weights" audit --model-sha256 "$MODEL" --checkpoints "$CK"
python scripts/workshop/replay_neighbor_players.py --model-sha256 "$MODEL" \
  --checkpoints "$CK" --verify reports/neighbor-players-replay.json
```
