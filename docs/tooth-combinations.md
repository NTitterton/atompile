# Can a model combine useful edits?

Give the designer a complete gear. Let it try each of three alternative cuts on each tooth while keeping the other fifteen fixed. There are **49 drawings** including the draft. Which sixteen cuts should it use together? The best edit on one tooth might depend on which cut it has to work next to.

This follows [Whole Pattern](whole-pattern.md), where a model had to draw all sixteen teeth from the operating conditions alone. The cost, balance check and equal-mass parts stay fixed. Here the model and the simple rules both have access to measurements before committing.

[Play the game from AtomPile tables](combination-tables.md) with all 49 observed designs, or [score a population on a CPU](combination-tables.md#score-a-population-on-a-cpu). The [results](#did-the-120b-designer-use-combinations) distinguish following a rank from predicting an interaction.

## What can the players see?

Start with the balanced drawing that minimized the total training cost for the request’s register. One measurement gives eight costs for one drawing. Hold the indicated output torque fixed through a turn. At each angle, square the difference between the input torque and half the signed load. Average over angles. Cap large errors and retain failed poses under the [original rules](whole-pattern.md#what-can-change). The shape’s balance penalty is separate and known from its sixteen digits.

The [49 observations](../src/atompile/tooth_combinations.py) give each tooth a list of four possible cuts in ascending order of average cost under the eight loads. The draft supplies the unchanged option. Ties prefer the lower digit. The prompt summarizes that list. For example, `301/024` means that cut 3 was best, followed by 0, 1 and the remaining cut 2. The last three digits encode how far the other options fell behind the best. A bin is the integer part of log₂(1 + gap), capped at 9, with the gap in (pN nm)². The prompt also gives the best cut at each tooth under its worst load and the eight draft costs, rounded down and capped at 999,999.

| Version | What answer 0 means for `301/024` | What answer 3 means |
| --- | --- | --- |
| Physical index | Cut 0, second by mean cost | Cut 3, first by mean cost |
| Ranked | First by mean cost, cut 3 | Fourth by mean cost, cut 2 |

Both versions aim to produce the best physical drawing. Put every logit into physical order before computing the teaching loss, reward or final action. Each tester still chooses one of eight loads. Supervise the same GPT-OSS-120B adapter for four epochs, then fork its weights. Train for six epochs against a uniform opponent or six with a second learning player. Keep the [exact reward expectation](whole-pattern.md#how-can-we-train-against-that-many-machines), three seeds, optimizer and final checkpoints.

## How much do combinations matter?

One angular measurement can depend on up to four consecutive teeth, including across the seam between teeth 15 and 0. If no two edits share any four-tooth window, each angle changes at most once. Adding up the individual changes must give the exact cost before the balance check. There are 173 such subsets of the sixteen positions, including the empty set. We check that identity at each installation.

Compare seven controls on the same observations.

| Control | How to choose the cuts |
| --- | --- |
| Draft | Keep all sixteen. |
| Single | Take the best measured drawing by mean cost. |
| Separate | Consider the 173 separated subsets of the best individual changes. Take the one with least mean cost. |
| Independent | At every tooth take the best individual cut by mean cost. |
| Greedy | Start with Independent. Predict each load cost by adding measured changes. Make the single change with the lowest predicted worst cost, breaking ties by mean cost and then word. Stop after 16 changes or at a fixed point. |
| Nearest | Copy the training target with the same register and smallest scaled distance in spacing, axial offset and lower torque. |
| Corrected | Borrow the nearest training request’s complete cost table. Replace its single-edit effects with those measured at this installation and solve for the balanced pattern with smallest predicted mean cost. |

The corrected control keeps the interactions from an earlier installation. For each single change, subtract the training change in cost from the new one. Add this difference to the training score whenever that cut is present. Use costs per angle so both phase counts carry the same weight. A constant difference in the drafts does not affect the choice. This rule can predict combinations that the designer hasn’t tried.

## What is held out?

Use the 1,024 original training requests. The in-sample experiment uses all of them when fixing the eight starting drawings. Repeat the controls while leaving out one entire displacement pair at a time, including all eight registers and the neighboring load bands. The initial single-edit check helped motivate this study. Treat the training figures as exploratory.

The [new ledger](../reports/combination-inputs.json) uses four further pairs of mounting errors, all eight registers and 15 load bands per placement. The first band begins at 713 pN nm. Each band includes four magnitudes separated by 25 pN nm and both directions. No signed test load or pair of displacements appears in either split of Whole Pattern. Use both angular grids together for 512 samples per turn. The four displacements are a small sample within the same gear family.

**The primary comparison** subtracts the Independent control’s worst-load cost from the ranked self-play policy’s worst-load cost for each request. Average over all 480 requests and all three seeds. Lower is better. Report both encodings, each seed and displacement, the other controls, failures and mean cost as well. Score every submission. An answer with an unacceptable center shift keeps the original penalty.

The [protocol](../configs/tooth-combinations.json) separates the stages. Freeze both fitted models before revealing any test observations. Commit the new force-table digests, the 49 observations and control proposals. Keep the remaining costs out of the prediction process. Publish both sets of repeated proposals before full grading. Only then solve for the balanced minimum mean-cost drawing on each test table. A static torque error is one aspect of the design. Tests of efficiency during motion and compliance under load remain separate.

## Check the setup

Use the [Whole Pattern training tables](whole-pattern.md#how-do-we-know-the-torque-tables-agree) and the fixed drawing archive. In a checkout with the reports, verify the requests and rebuild the training inputs and leave-one-displacement-out controls in reverse elimination order.

```sh
python scripts/workshop/combination_controls.py plan --verify
python scripts/workshop/combination_controls.py train --verify \
  --plan 0447b807536f27e7ba96630f2225309509a7001512a5b1314fca05fde5093491 \
  --root runs/whole-pattern
```

Use `--record` for a new experiment in a directory without its outputs. Keep test measurements separate.

## What did the training controls find?

Taking the best cut separately at every tooth changed 4,333 digits from the drafts across the 1,024 training requests. The actual cost differed from adding the individual effects on at least one load in **808 of 1,024**. The Separate rule changed 2,278 digits and reproduced every predicted cost exactly. Independent made the exact mean-cost winner 173 times, Separate 102. This comparison used a draft fitted on those same installations.

The stronger test within training omits **all 128 requests at the same displacement** while choosing the register draft and finding a neighbor. The controls may still see the same 49 measurements on the current request. Compute each rule’s combined costs using the complete angular table only after it chooses a pattern. The [record](../reports/combination-controls.json) and [compressed training observations](../reports/combination-probes.json.gz) reproduced on the Spark when solving in reverse around the ring.

| Rule | Mean cost | Worst-load cost | Exact mean-optimal drawings out of 1,024 |
| --- | ---: | ---: | ---: |
| Draft | 30,295.51 | 33,021.69 | 0 |
| Single | 29,973.10 | 32,526.69 | 0 |
| Separate | 29,854.69 | 32,391.91 | 45 |
| Independent | 29,884.27 | 32,441.01 | 68 |
| Greedy | 30,194.31 | 32,305.90 | 0 |
| Nearest | 30,011.85 | 32,820.69 | 31 |
| Corrected | 29,751.38 | 32,409.73 | 300 |

Costs in (pN nm)² use equal weight per request. The corrected neighbor found **300** exact drawings and the lowest mean cost. Greedy gave the best worst-load score despite missing every mean optimum. No rule produced an unbalanced drawing in either training comparison. These results leave the test comparison unchanged.

## Check the private table construction

The [measurement code](../src/nanollm/workshop/combination_forces.py) repeats each of 64 combinations of placement and angular phase. On the second pass it processes them in the opposite order. Keep the signed integer data private through the submission stage. The receipt contains the file hashes and byte counts. Only after both training runs have been recorded, construct the probes from the original individual angle readings. Check against the four-tooth windows, then check the four possible tooth-0 choices on the first drawing directly with all atoms present.

```sh
PLAN=$(shasum -a 256 reports/combination-inputs.json | cut -d' ' -f1)
for action in record verify
do
  python scripts/workshop/combination_forces.py tables --plan "$PLAN" \
    --root runs/combination-tables --workers 2 --"$action"
done
```

The signed values have the same [layout and units](whole-pattern.md#how-do-we-know-the-torque-tables-agree) as Whole Pattern. Use the new load list for every table. Interleave the phases to reconstruct 512 angles, then select the eight requested torques from the 36 available at each placement.

## Can the two encodings use the same training run?

The inputs are paired. The [training prompts](../reports/combination-tokens.json) each use 358–360 tokens in a row of width 384. Both encodings contain 367,296 tokens over 1,024 unique rows. Every digit continuation at each of the seventeen answer positions passed the tokenizer check. The two sets of token IDs differ. The positions of the answer markers match exactly. Passes through blocks 0–34 use groups of four. The final block sees groups of sixteen. Keep the order fixed because [batch neighbors can change a prediction](ranking-batches.md).

Fit new weights for each encoding. Only the meanings of answer columns change. For example, if the order of cuts on one tooth is 3, 0, 1, 2 then columns **1, 2, 3, 0** hold the evidence for physical cuts 0, 1, 2, 3. The [trainer](../src/nanollm/workshop/combination_fit.py) reorders those four columns before computing either loss. A tie in the final scores goes to the lower physical index in both layouts. The tester’s eight columns keep their original order. The program checks the two arrays of targets and payoffs against the hashes from the earlier run without feedback.

Use the pinned checkpoint and numerical stack from [Whole Pattern](whole-pattern.md). Check the existing tokenizer record once, then compute a separate frozen prefix for each encoding. The model and feature directories below must be new when starting from scratch.

```sh
FEEDBACK=$(shasum -a 256 reports/combination-controls.json | cut -d' ' -f1)
TOKENS=$(shasum -a 256 reports/combination-tokens.json | cut -d' ' -f1)
python scripts/workshop/combination_queries.py tokens --feedback "$FEEDBACK" --verify
for order in physical ranked
do
  cache=runs/combination-prefix-$order
  dir=runs/combination-models-$order
  set -- --feedback "$FEEDBACK" --tokens "$TOKENS" --order "$order"
  python scripts/workshop/combination_queries.py cache "$@" --cache "$cache" --record
  python scripts/workshop/combination_queries.py cache "$@" --cache "$cache" --verify
  set -- "$@" --root runs/whole-pattern --output "$dir"
  python scripts/workshop/combination_fit.py "$@" --cache "$cache" --fit
  python scripts/workshop/combination_fit.py "$@" --record
  python scripts/workshop/combination_fit.py "$@" --verify
done
```

Use `--record` for a fresh set of fit reports. Preserve previously published reports for comparison. The last two commands check the factors and replay the losses on CPU from the saved training scores, physical teacher and integer payoffs. Independent forward passes of the held-out questions are a separate test.

## Did the designer learn a combination or a shortcut?

**Every trained designer in the ranked layout picked the first option at every tooth of every training example.** That reproduces the Independent rule exactly. It gets the right cut at 85.31% of sites, but the entire mean-optimal drawing only 173 times in 1,024. It cannot resolve a case where two individually good edits get in each other’s way. [One Tooth](one-tooth.md) tests whether a designer can fix one such mistake.

We checked [all 147,456 decisions](../reports/combination-ranks.json) for the nine ranked designers. There were no ties for first. Before training, the ranked base model made 2,096 choices different from Independent. Those affected 963 of the 1,024 drawings. The nine designers trained with physical indices never produced a complete Independent drawing. They never exactly reproduced a target drawing either.

These numbers cover only the **training** requests. They use the draft built on all training locations, so the relevant control is the in-sample column of the [control report](../reports/combination-controls.json). Costs are mean squared torque errors in (pN nm)² including any balance penalty. For each request take the largest of eight costs before averaging in the last column.

| Answer layout | Designer | Correct cuts | Mean cost | Worst-load cost |
| --- | --- | ---: | ---: | ---: |
| Physical index | Base | 37.79% | 31,289.22 | 34,960.76 |
| Physical index | Supervised | 46.05% | 32,206.94 | 35,752.54 |
| Physical index | Uniform opponent | 41.95% | 31,152.16 | 34,727.36 |
| Physical index | Self-play | 42.30% | 31,035.34 | 34,277.82 |
| Ranked | Base | 75.46% | 30,018.05 | 32,791.32 |
| Ranked | Each trained method | 85.31% | 29,737.63 | 32,292.80 |

The [physical](../reports/combination-fit-physical.json) and [ranked](../reports/combination-fit-ranked.json) runs used identical labels, training payoffs and seeds. Each layout produced 12 adapters including the testers. Across the six fits the CPU replay checked 6,144 optimizer steps. The largest discrepancy between mean objectives was below 2 × 10⁻¹⁵. The tester chose the last load in 3,070 of 3,072 physical training games at final evaluation, and all 3,072 ranked games.

The main test still compares ranked self-play with Independent on fresh measurements and installations. Record every policy regardless of the training outcome. In particular, use the physical cuts when comparing a proposal with the independent rule. The same output digit can mean a different cut on the next tooth.

To check the result, give the [position check](../scripts/workshop/combination_ranks.py) either the parent of the two training directories or the exported adapter folder. This reads only training scores and training observations.

```sh
python scripts/workshop/combination_ranks.py --models runs --verify
python scripts/workshop/combination_ranks.py --package artifacts/experiments/combination-players --verify
```

## Which drawings were available before the test?

Both passes over the [64 force tables](../reports/combination-equilibria.json) matched. At the first installation we checked the original gear and all three alternatives for tooth zero with a separate whole-assembly calculation. Across 512 angles, 36 signed loads and four drawings, **all 73,728** signed values agreed exactly with the table. No pose stopped in that check.

The [observations](../reports/combination-observations.json.gz) contain 49 measured patterns per request. The [seven control predictions](../reports/combination-observations.json) use the same inputs as the two sets of test prompts. Independent changed 3,994 of 7,680 teeth and proposed 45 distinct patterns for 480 requests. The number of changes from each draft ranged from five to twelve. Greedy agreed with Independent six times. None of the other five controls proposed the same drawing as Independent on a matching request. Keep every submission for grading.

## Submit both encodings

The [submission command](../scripts/workshop/combination_players.py) takes the 49 observations and the frozen models. It has no option to supply a force table. In each of two fresh GPU processes it rebuilds the test activations from the checkpoint and scores the 480 prompts. The recording step checks the activation digests and every byte of the 322,560 output logits per encoding. It converts each ranked column back to the corresponding cut by two independent indexing methods. For example, if two output columns tie for first, the order of the **physical cuts** breaks the tie.

The observations file records both model digests. Keep the two-phase tables private until publishing all proposals. Use the following once both model sets have been frozen. The short helper reads a local file’s SHA-256 digest.

```sh
file_sha256() {
  shasum -a 256 "$1" | cut -d' ' -f1
}
set -- --plan "$(file_sha256 reports/combination-inputs.json)" \
  --tables "$(file_sha256 reports/combination-equilibria.json)" \
  --fits "$(file_sha256 reports/combination-fit-physical.json)" \
  "$(file_sha256 reports/combination-fit-ranked.json)" \
  --training runs/whole-pattern --root runs/combination-tables
python scripts/workshop/combination_forces.py probes "$@" --verify
OBS=$(file_sha256 reports/combination-observations.json)
for order in physical ranked
do
  path=runs/combination-play-$order
  set -- --order "$order" --observations "$OBS"
  for trial in 1 2
  do
    python scripts/workshop/combination_players.py "$@" --predict \
      --models "runs/combination-models-$order" --output "$path$trial"
  done
  python scripts/workshop/combination_players.py "$@" --record \
    --output "${path}1" --repeat "${path}2"
done
```

Use `--record` first for probes on a new experiment. An independent run should keep its own submission receipts. Timing and allocator statistics can change even when all scores match.

## What did the designers submit?

All nine trained [ranked designers](../reports/combination-choices-ranked.json) reproduced the Independent rule on **every one of the 7,680 held-out tooth positions**. That is 69,120 decisions across policies and seeds. Each produced the same 45 distinct patterns across the 480 questions. The unadapted model with that layout returned the same entire gear on only 23 requests.

No trained [physical-order designer](../reports/combination-choices-physical.json) matched Independent on an entire gear. They agreed with it on between 3,439 and 3,894 of 7,680 teeth. Different choices alone do not tell us which design will have the lower torque error.

Both GPU passes on the Spark agreed exactly on the 322,560 scores per layout. The [physical](../reports/combination-logits-physical.json.gz) and [ranked](../reports/combination-logits-ranked.json.gz) score arrays fix the decisions before grading. The [one-tooth proposals](one-tooth.md#which-repairs-did-the-designers-choose) use the same observations.

## Compare all 27 proposals

Keep the seven controls, the two unadapted prompt layouts, and three seeds for each encoding and training method. Each tester plays the self-play designer with the same layout and seed. Tester regret is the extra cost the strongest of the eight available loads would have imposed, averaged over requests. A tester gets credit for any tie for the highest cost on an informative request.

After the second submission, find the minimum mean-cost balanced drawing on every table. For each design and the hindsight drawing, recover all 4,096 signed angle readings per request, including failure codes. The [reader](../src/atompile/combination_results.py) checks their cost against the four-tooth sums. An edit’s interaction is the observed cost before the balance penalty minus the additive prediction. It must vanish at every load for changes separated by at least four positions around the ring. Overlapping changes can still have zero interaction.

```sh
set -- --root runs/combination-tables --observations "$OBS" \
  --choices "$(file_sha256 reports/combination-choices-physical.json)" \
  "$(file_sha256 reports/combination-choices-ranked.json)"
python scripts/workshop/grade_combinations.py "$@" --verify
python scripts/workshop/check_combinations.py \
  --result "$(file_sha256 reports/tooth-combinations.json)"
```

Use `--record` before `--verify` in a new experiment. Verification reverses the order of installations, phases and tooth elimination. The last command rechecks decisions, penalties, interaction terms and aggregate scores from the smaller archive without reading the angular tables. It cannot independently establish the minimum.

## Did the 120B designer use combinations?

**The ranked self-play designer tied Independent exactly.** This was the primary comparison. Every seed submitted the same physical gear as Independent on every request. All four displacement groups had a zero difference. A high score here cannot distinguish learning to combine teeth from following the ranking at each tooth.

**Unadapted GPT-OSS-120B in physical order had the lowest worst-load cost among the submitted methods after averaging each training method across seeds.** It beat Independent on 297 requests and lost on 183. Its mean saving was 233.35 (pN nm)², or 0.71%. The difference varied with shaft placement. Relative to Independent, the changes on the four displacement pairs in test order were −202.71, +1.92, −447.41 and −285.20. We selected this comparison after looking at the scores. A later [fixed drawing check](probe-swaps.md#what-happened-with-one-fixed-drawing) found that repeating cut 0 beat this entire field on average worst-load cost.

The [feedback experiment](probe-swaps.md#did-the-right-feedback-improve-the-drawing) held the printed installation fixed and supplied the measured cost changes from other installations. It changed 1,343 of 1,440 unadapted drawings, yet the average worst cost fell by 6.07 (pN nm)². All three self-play seeds benefited from correct feedback. Their absolute cost was still higher than the unadapted model’s.

| Method | Worst load | Mean load | Worst minus Independent |
| --- | ---: | ---: | ---: |
| Independent | 32,779.33 | 31,019.08 | 0.00 |
| Draft | 34,422.61 | 32,469.61 | 1,643.27 |
| Single | 33,789.03 | 31,880.86 | 1,009.70 |
| Separate | 33,341.92 | 31,491.86 | 562.59 |
| Greedy | 32,637.39 | 31,001.81 | −141.94 |
| Nearest | 34,797.88 | 32,688.21 | 2,018.55 |
| Corrected | 34,744.97 | 32,547.86 | 1,965.64 |
| Unadapted, physical | 32,545.98 | 30,772.18 | −233.35 |
| Supervised, physical | 34,765.68 | 32,426.11 | 1,986.35 |
| Uniform opponent, physical | 32,685.77 | 30,816.44 | −93.56 |
| Self-play, physical | 33,626.99 | 31,457.84 | 847.65 |
| Unadapted, ranked | 32,777.40 | 31,057.17 | −1.94 |
| All three trained methods, ranked | 32,779.33 | 31,019.08 | 0.00 |
| Minimum mean in hindsight | 32,258.83 | 30,569.82 | −520.51 |

Costs are in (pN nm)². For the worst-load column, take the largest of the eight costs on **each** answer and average those maxima. Lower is better. The last line chooses a balanced gear after seeing the answer table. It optimizes mean cost, so its worst-load value is a reference only. Among the seven rules with access to the probes, Greedy had the lowest average worst-load cost.

The same physical-order model trained against uniform loads produced the best individual seed. The seed numbers in the [report](../reports/tooth-combinations.json) are 2731503 to 2731505. Selecting a seed after seeing these results would answer a different question.

| Training with physical answers | Seed 1 | Seed 2 | Seed 3 |
| --- | ---: | ---: | ---: |
| Supervised | 35,327.13 | 34,479.38 | 34,490.53 |
| Uniform opponent | 32,903.62 | 32,647.60 | 32,506.10 |
| Self-play | 33,777.77 | 33,309.96 | 33,793.24 |

All 27 submissions finished all 480 requests. No answer incurred the balance penalty, a missing pose or a clipped error. Testers learned a narrow strategy. The three ranked testers always chose the highest negative load and each found the true worst load on 367 of 480 requests. The physical-order testers found it 460, 435 and 453 times. They tested different gears.

The [complete observations and answers](../reports/combination-scores.json.gz) include each load separately. On Independent, 479 of 480 requests had some interaction between edits. An additive estimate can be useful even when it misses that interaction. [One Tooth](one-tooth.md#did-the-training-gain-survive) tests a single correction.

## Recover one designer's move

Both proposals are available. [Download the players](combination-tables.md) for live inference. To replay from the [saved scores](../scripts/workshop/design_combination.py), use a checkout with the training dependencies. The default reads the original request, draft, feedback and recorded logits without loading the checkpoint. Both examples answer the same question.

```sh
python scripts/workshop/design_combination.py --index 16 --order physical
python scripts/workshop/design_combination.py --index 16 --order ranked
```

`decision.word` always names the 16 actual cuts. For the ranked view, `decision.columns` says where those cuts stood in the individual rankings. Compare `answer_logits` with `cut_logits` to see how the columns moved. Resolve ties in physical order. The self-play result also includes the tester’s load and the unmodified model’s eight scores. Subtract those base scores in float32 before choosing a load.

For live inference add `--live --model-sha256 "$MODEL"` and specify the GPT-OSS checkpoint directory with `--checkpoints`. A published question preserves its group of 16, including the other prompts, because regrouping can change the model’s answer. For a new game, save a JSON object with only the `request` and `feedback` fields of the output and use `--live --request game.json` in place of `--index`. This uses a single request and expects two angular phases of observations. It validates the format. To check the measurements against the full tables, use the [table reader](combination-tables.md).

## Export the two adapter sets

Each layout gets three seeds and four separately loadable roles per seed. The first self-play designer occupies the root of its layout. The physical set is at the top level and the cost-ranked set is in `ranked/`. Resolve paths in each `architecture.json` relative to that file. Never mix the prompt from one layout with the adapters from the other.

For a fresh export, use both sets of training and prediction folders above and the [matching local data release](combination-tables.md#rebuild-and-check-the-archive). Supply the two proposal hashes in physical, ranked order. The export saves both raw forward passes for each layout. Only the training scores have already been rearranged into physical order.

```sh
combo_hash() { shasum -a 256 "$1" | cut -d' ' -f1; }
python scripts/workshop/export_combinations.py build \
  --physical runs/combination-models-physical runs/combination-play-physical1 runs/combination-play-physical2 \
  --ranked runs/combination-models-ranked runs/combination-play-ranked1 runs/combination-play-ranked2 \
  --seal "$(combo_hash reports/combination-choices-physical.json)" "$(combo_hash reports/combination-choices-ranked.json)" \
  --manifest "$(combo_hash artifacts/experiments/tooth-combinations/manifest.json)"
MODEL=$(combo_hash artifacts/experiments/combination-players/manifest.json)
python scripts/workshop/export_combinations.py audit --model-sha256 "$MODEL"
python scripts/workshop/export_combinations.py audit --model-sha256 "$MODEL" --verify
python scripts/workshop/combination_replay.py --model-sha256 "$MODEL"
```

The CPU audit loads each adapter through PEFT, checks all query markers, reconstructs the payoffs and verifies both training histories. It then decodes both copies of each submission and checks the scores against the decisions and outcomes in the tables. The last command needs the original GPU stack and model weights. It recomputes the first 35 blocks for both layouts and compares all final-block scores and the first self-play example for each layout.
