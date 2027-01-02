# Can GPT-OSS make better use of the surrounding teeth?

On the first [480 drawings](brake-players.md#did-the-players-improve-on-new-wheels), a rule counting adjacent triples beat the self-play ensemble. We [exchanged answers between drawings](matched-cuts.md) with holes in the same positions. Both methods changed their answer just as often, but the local rule lost more when deprived of the correct assignment. This raises a question about which parts of the geometry the model uses. The original score could also be sensitive to how the gears were simulated.

## When to run this test

First, take the [same choices to both finer grids](fine-cuts.md). Let D be the original difference in mean credit between self-play and supervision on those 480 drawings. Let F be the difference using joint fine credit. Run the new training only if **F > 0 and |F − D| < D**. Use the integer sums before rounding. If this fails, report the result and pause this comparison to investigate the dynamics. This condition concerns the original models. It does not select any of the new proposals.

## What the player sees

Changing one tooth affects three overlapping triples. For a cut at position X they run from X−2 to X, from X−1 to X+1 and from X to X+2. Seeing the middle triple alone leaves two of those five digits implicit. The complete rim appears at the start of the question.

Show a completed triple at X followed by the pair at X−2 and X+2, then do the same at Y. Wrap at the ends. Fill **both** holes before reading any digits, including cases where the neighborhoods overlap. For example, when the five consecutive cuts are `30123` the middle triple is `012` and the outer pair is `33`. The visible marker contains `01233`. The masked marker contains `01299`. Nine is outside the alphabet of legal cuts. The marker also identifies the action, the inspector’s opening and its original incomplete triple.

Give both groups the same 168-token introduction and 16 markers of 13 tokens each. Use eight padding positions. Both players can read the same original rim and receive identical training feedback. The change makes existing information explicit and changes the digits the tokenizer sees. A positive result by itself would tell us little about the mechanism inside the model.

## Matched training

Follow the [registered procedure](../configs/outer-pairs.json) and [Brake Players](brake-players.md). Fit each presentation separately on the original 1,920 practice games at 20 fs. For each of three seeds, fit both roles for six supervised epochs. Branch for four epochs with a fixed opponent and four with live self-play. Hold initialization, order, batches, optimizer and losses fixed across presentations. This gives 5,040 paired updates and 80,640 presentations per role in each group. The final attention adapters have 331,776 trainable parameters each.

## Compare on new drawings

Use the [Reward Steps](reward-steps.md) test of four new drawings at each of 120 pairs of positions. Average the three seeds’ action probabilities at each stage as in Brake Players. Record the scores in both evaluation orders. Publish all six sets of decisions and the independent Reward Steps answers **before simulating any of those test wheels**. Share a measurement only for an identical oriented gear under the same launch conditions. Repeat new measurements in reverse order and check the repeating wheel in both traversals.

The primary comparison is **visible self-play minus masked self-play**. Give each drawing the mean work credit over all 128 starts. Require the same start to pass all five loads at both 5 and 1.25 fs. Keep failures at zero and average the two integer credits for each pass. The denominator of the pooled difference is 122,880,000,000.

For each of 20,000 draws with NumPy `default_rng(270102401)`, take four paired samples with replacement within each site pair in lexicographic order. Require both a positive mean and a positive lower endpoint at one-based rank 500. Report the interval through rank 19,501. Compare with supervision, fixed opponents, the original self-play model, the local rule and `00` as secondary checks. The uncertainty describes sensitivity to the particular drawings under this mounting and set of loads. Keep the [reward experiment](reward-steps.md#decision-rule) separate.

## Recreate the prompts

Use the [training environment](../AGENTS.md#checks) with the original tokenizer. Set `QUESTIONS` to the SHA-256 of `reports/reward-questions.json`. Make the input record in a checkout without it, or run `rebuild` alone with the published file present.

```sh
export PYTHONPATH=src
script=scripts/workshop/outer_pairs.py
for stage in tokens rebuild
do
    python "$script" "$stage" --questions "$QUESTIONS" --checkpoints "$CHECKPOINTS" || exit 1
done
```

The [encoder](../src/nanollm/workshop/outer_pairs.py) checks the entire prefix up to each answer and both possible next digits against the tokenizer. Each pair of views must differ at exactly 32 positions, one per displayed outer pair. The first two are zero-based positions 172 and 175. The 16 answer markers and all the padding positions have to match. The two passes reverse the order of views, splits and groups while keeping the membership of each group fixed.

## How to train and audit both teams

The [training code](../src/nanollm/workshop/outer_training.py) checks the [numerical rule](#when-to-run-this-test) against the digest of `reports/fine-cuts.json` before loading a model. Use that digest for `FINE`, the digest of `reports/outer-inputs.json` for `TOKENS` and the same `QUESTIONS` as above. Supply a fresh output directory with space for both teams. Use the CUDA training environment and run each presentation in its own process.

```sh
export PYTHONPATH=src
outer_run() {
    python scripts/workshop/outer_training.py "$@" --fine "$FINE" \
        --tokens "$TOKENS" --questions "$QUESTIONS" --output "$OUT" \
        --checkpoints "$CHECKPOINTS"
}
outer_run preflight &&
outer_run train --view masked &&
outer_run train --view visible &&
outer_run record &&
outer_run verify
```

Both teams start with the same model revision and use the original seed-specific initialization. Each uses its own input activations, reference scores and model files. Reconstruct the losses and their derivatives with respect to the digit scores from the saved traces on the CPU. Require identical training settings and distinct checkpoints across the two presentations. To check an existing report against retained local weight and trace files, run `verify` alone.

## Freeze the designers’ answers

Use the [original pooling rule](brake-players.md). Recompute the unmodified checkpoint’s score for each presentation of each drawing. Subtract that margin from each adapter’s margin before taking a softmax. Average the three resulting 16-way distributions, round to 12 decimal places and break any tie by the earliest marker. Keep the two views separate.

Set `TRAINING` to the digest of `reports/outer-training.json` and `VOTES` to a separate empty directory. The repeated pass reverses presentation, group, model and final batch order. The script checks raw digit scores and prefix digests before it will record the choices.

```sh
export PYTHONPATH=src
outer_choices() {
    python scripts/workshop/outer_choices.py "$@" --fit "$TRAINING" \
        --checkpoints "$CHECKPOINTS" --models "$OUT" --output "$VOTES"
}
outer_choices preflight &&
outer_choices predict --view masked &&
outer_choices predict --view visible &&
outer_choices repeat --view visible &&
outer_choices repeat --view masked &&
outer_choices record &&
outer_choices verify
```

After publication, `PYTHONPATH=src python scripts/workshop/outer_choices.py check --sha256 "$CHOICES"` will reconstruct the six ensembles from the stored logits using the digest of `reports/outer-choices.json`. This step requires neither live inference nor test simulations.

## Measure shared gears once

The [trial selector](../src/atompile/outer_scores.py) takes both published sets of choices and reconstructs the exact 16-digit wheels. A wheel already scheduled for Reward Steps contributes its full observations to both studies. A rotation cannot substitute for the same initial orientation. Run both traversals for the remaining wheels, including an extra repeating control. Require identical control measurements and check all three shared policies against the published Reward Steps scores.

Use the [native build](../AGENTS.md#checks) and full indexed fields. Set `REWARDS` to the digest of `reports/reward-choices.json` and `PLAN` to the digest of `reports/outer-trials.json` after making the schedule. The schedule and traversals require only the choices. Supply `REFERENCE`, the digest of `reports/reward-results.json`, for the final scoring steps.

```sh
export PYTHONPATH=src
tool=scripts/workshop/outer_scores.py
python "$tool" plan --choices "$CHOICES" --rewards "$REWARDS"
python "$tool" confirm --choices "$CHOICES" --rewards "$REWARDS"
for stage in measure repeat
do
    python "$tool" "$stage" --plan "$PLAN" --workers 2 || exit 1
done
for stage in record verify
do
    python "$tool" "$stage" --plan "$PLAN" --reference "$REFERENCE" || exit 1
done
```

Use `check --plan "$PLAN" --reference "$REFERENCE" --sha256 "$RESULT"` with the digest of `reports/outer-scores.json` to replay the published report. The paired comparison records work on shared passing starts and the separate credit for starts gained and lost.

## Did the prompts match?

A second implementation constructed [all 4,800 prompts](../reports/outer-inputs.json) from the rim strings and checked the whole text, token sequence and answer positions against the first encoder. Each pair of presentations differed in exactly 32 tokens, from positions 172 and 175 for `00` to 367 and 370 for `33`. Over all 2,400 drawings the changes cover 76,800 positions. Both views retain all 16 action labels, openings and original triples. This check uses no new training or test measurements.

Use `TOKENS=c8ac5d2b82d528ae0aa228bdce508506d38bf4b26d9a469cf753511b663fac15` with [the 480 new drawings](reward-steps.md#which-drawings-are-new).

## Decision before training

The original mean advantage over supervision was 0.001661985. With the same answers at both finer settings it was 0.000255084. This meets the predeclared condition for training both views.

Use the [published secondary test](../reports/fine-cuts.json) with SHA-256 `7adb738c3a446ab77e0ebe1247c85bc720976392865b7ee600e5c53777dff930`. On a shared denominator of 122,880,000,000, the original numerator is 2 × 102,112,363 and the new numerator is 31,344,691. The absolute movement is 172,880,035. The allowed range for the new numerator is strictly between zero and 408,449,452. This rule controls which experiment to run. It cannot establish a gain for either new presentation.

## Try both views

The archive needs the paired training runs and the motions of all submitted test gears. The reader and game code are available separately.

A row in `questions` describes the proposed cuts in one of two ways. Each pair shares the same ID and physical wheel. The first of the 480 test drawings gives `00:00099/00399@00:045=` when masked and `00:00033/00300@00:045=` when visible. Cut 00 has the same effect either way. Start from the [prompt table](../src/atompile/cut_contexts.py) alone to compare predictions without exposing answers.

```sh
python scripts/download_tables.py cut-contexts --table questions test --limit-mb 5
python -c 'from atompile import cut_contexts as c; print(next(c.paired_questions(c.evidence("artifacts/tables/cut-contexts"))))'
```

The 1,920 training drawings share one game per pair of descriptions. To play, download these two tables.

```sh
python scripts/download_tables.py cut-contexts --table games train --table questions train --limit-mb 14
```

Choose cuts 2 and 1 and challenge opening 3.

```python
from atompile import cut_contexts as study

db = study.evidence("artifacts/tables/cut-contexts")
pair = next(study.paired_questions(db, "train"))
game = next(study.games(db))
assert pair["visible"]["id"] == pair["masked"]["id"] == game.id
for prompt in pair.values():
    print(prompt["drawing"], prompt["markers"][9])
row = game.play("21", 3)
print(row["word"], row["score"], row["regret"])
```

`score` averages credit over all 128 starts. `regret` compares this choice with the best of all 16 edits at the selected opening, averaging its eight starts. Both values use the original 20 fs training measurements.

```sh
python scripts/download_experiments.py cut-contexts
OPENBLAS_NUM_THREADS=1 python -c 'from atompile import cut_contexts as c; print(c.replay(c.evidence("artifacts/experiments/cut-contexts")))'
```

The [standalone replay](../src/atompile/context_replay.py) reconstructs both descriptions, checks every practice payoff and recomputes the held-out choices and scores. Each test gear has two fine trials per start and load. Some gears also appear in [Reward Pairs](reward-steps.md) and use those exact measurements. There is no test score for an untried completion. The six new ensembles submit one design each, and the remaining three entries are shared controls. Group by drawing ID across views and releases before splitting.

## Use the context players

The public model package requires both training runs and replay of the submitted designs.

Keep the test drawing fixed and change the presentation. The [command](../scripts/workshop/try_context_players.py) uses the matching weights and prompts together. The recorded path needs only the model package and CPU dependencies.

```sh
export PYTHONPATH=src
tool=scripts/workshop/try_context_players.py
python "$tool" --index 479 --view masked
python "$tool" --index 479 --view visible
python "$tool" --index 479 --view visible --policy fixed --seed 27010172
```

Indices start at zero. The default policy uses the three self-play designers in the selected view. `--policy supervised` stops after six passes, `--policy fixed` selects the continuation against fixed distributions, and `--policy league` uses changing opponents. For `--policy base`, the original checkpoint scores that same prompt. Each entry in `probabilities` gives one cut’s share in trillionths, in order from 00 through 33. These are relative preferences among the 16 choices.

Only designers submitted decisions on the test set. To query an inspector or supply another wheel, use the training environment and the same base checkpoint.

```sh
python "$tool" --live --checkpoints "$CHECKPOINTS" --role inspector --index 479 --view masked
python "$tool" --live --checkpoints "$CHECKPOINTS" --drawing X00Y002311200000 --view visible
```

For a new question the tool builds one batch of 16 with 15 other drawings from practice. On a test question it keeps the original batch intact. The [full replay](../scripts/workshop/replay_context_players.py) recomputes both sets of test prompts and all 307,200 filed digit scores. Each view uses its own base scores. Inspectors choose an opening from 0 through 15. A proposal still needs a separate simulation to measure its performance.

## Matched fits

Both groups completed [all 10,080 paired updates](../reports/outer-training.json) on the Spark. The masked run took 3,184 seconds and the visible run took 3,157. We checked the hashes and tensor shapes of all 36 distinct adapters, then independently reconstructed the practice ensembles from their recorded logits. This table uses the 1,920 **training** drawings. The last column counts cases where both views picked the same edit.

| Stage | Masked work | Visible work | Same choice |
| --- | ---: | ---: | ---: |
| Supervised | 0.340800 | 0.341957 | 528 |
| Fixed opponents | 0.343390 | 0.343572 | 659 |
| Self-play | 0.343246 | 0.343273 | 670 |

The self-play ensembles chose different edits on 1,250 of the practice wheels while earning nearly identical mean credit. The registered comparison uses fresh drawings and a finer simulation. None of these training figures enter the decision.

## Were the test choices different?

Yes. Each group saw the same 480 test wheels. We checked all [307,200 raw digit scores](../reports/outer-choices.json.gz) in reverse order and independently rebuilt the [six submissions](../reports/outer-choices.json) from the frozen and adapted margins. A unanimous vote means all three seeds independently preferred the same edit within one view. The last column compares the two ensembles.

| Stage | Unanimous masked | Unanimous visible | Same submitted edit |
| --- | ---: | ---: | ---: |
| Supervised | 127 | 71 | 126 |
| Fixed opponents | 205 | 224 | 159 |
| Self-play | 200 | 215 | 160 |

The self-play teams differed on 320 drawings. Their most frequent choice was `10` in both views. The measurements for these questions must wait for the independent [reward comparison](reward-steps.md) submissions. No launch grade enters these decisions.

## Reusing identical wheels

We checked the [complete launch list](../reports/outer-trials.json) twice against both sets of filed decisions. Of the 1,888 distinct completions here, 1,340 are already in [Reward Steps](reward-steps.md). We will take their recorded trajectories from that comparison. The other 548 wheels and a separate Uniform control need 702,720 launches on each traversal. Repeating the control checks that the two panels can be joined.
