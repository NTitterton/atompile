# Does a better simulation reward teach a better designer?

The best change to the [repeating wheel](five-brake-design.md) in a fast screen fell from 91 complete starts to 74 when both finer fields had to agree. The 18th wheel moved to the front. We used that same fast screen to train [the two players](brake-players.md). Would improving the reward during training change what the model does on a new drawing?

## Run the same training game twice

Start at the supervised GPT-OSS-120B designer and inspector saved for each of the three original seeds. Select two practice questions for each possible pair of missing teeth. Draw without replacement from the 16 training questions for that pair, in source order, with a single Python generator seeded at 270102101. Then sort the 240 selected indices. Reuse all 16 possible answers on those questions. No test question enters practice.

1. **Coarse.** Keep the original 20 fs scores for those 3,840 wheels.
2. **Fine.** Measure every answer at 5 fs and 1.25 fs with the full contact field. For each start, require all five brakes on both grids. Give a passing start the mean of its two integer work credits. Give any other start zero. Retain half units. Average over eight starts per opening as in the original game. Repeat all 4,915,200 launches in reverse order.

For each set of rewards, try both self-play and a fixed supervised opponent. Each pair receives eight passes over those same 240 questions in the same order with fresh optimizers, batches of 16, and the original game objective, penalties and learning rates. Each epoch shuffles the 240 row numbers with a new Python generator keyed by seed and zero-based epoch in the [protocol](../configs/reward-steps.json). The opponent roles, prompts and parameter counts stay fixed. The comparison changes the training signal. The original supervised model has already seen the coarse data, so this tests adding finer feedback to an existing model.

## Keep the decisions blind

Draw four new questions per pair of positions with the [original eligibility checks](five-brake-design.md#choose-two-teeth) and seed 270102102. Iterate pairs in ascending lexicographic order and preserve draw order within a pair. Exclude every historical rotation used for [Eight Moves](eight-moves.md), all 121 drawings in each of its starting neighborhoods and every subsequent drawing on its published paths. Reserve the rotations of all 16 completions immediately upon accepting a question.

The four new methods supply an answer to every question. Include the original supervised ensemble, original self-play ensemble, the local triple model fitted to all 1,920 original practice questions and the constant answer `00`. Give each model the same batches. Average answer probabilities across three seeds before choosing. Record the raw scores, reverse model evaluation order and require exact agreement before releasing answers. Freeze the answers before simulating any test wheel. A shared choice uses the same recorded trajectories.

## Decision rule

**Compare self-play with fine rewards against self-play with coarse rewards** on the new 480 questions. The test score is always the joint fine credit over all 128 starts. Keep zeroes in the denominator. Take the paired mean difference. Resample the four questions within each site pair with replacement and keep all methods attached to each sampled question. Use 20,000 draws, NumPy default_rng with seed 270102103, 120 pairs in order and four indices per pair per draw. Require a positive mean difference and a positive 500th sorted value. Report the central range from rank 500 through rank 19,501, both one-based. The interval describes sensitivity to the sampled drawings at this mounting and these loads.

Separately compare fine self-play against the fine fixed opponent and all reference designers. Count wins, ties, losses, coverage, distinct decisions and the effect of changing supervision on practice rankings. The primary score measures the combination of delivered work and coverage. It cannot identify an improvement in efficiency at matched starts by itself. Finer interpolation and integration also leave uncertainty about direct contact and flexible atoms.

## Recover the training measurements

Use the [native contact build](../AGENTS.md#checks) and the same full indexed fields as in [Fine Cuts](fine-cuts.md). The [runner](../scripts/workshop/reward_steps.py) checks six known pairs on both grids, in both orders. Each full traversal starts or ends with the repeating wheel as a separate control. It is excluded from the 3,840 training answers.

```sh
export PYTHONPATH=src
script=scripts/workshop/reward_steps.py
python "$script" control --workers 2
python "$script" confirm
```

Use `plan` once on a fresh output path before `confirm`. Set `PRACTICE` to the SHA-256 of `reports/reward-practice.json`. To regenerate the fields report in a checkout without it, run the following commands.

```sh
for phase in measure repeat record verify
do
    python "$script" "$phase" --practice "$PRACTICE" --workers 2 || exit 1
done
```

Use `--limit` to pause after a fixed number of newly computed wheels in a traversal. Restart the same phase against its existing output folder. The [reader](../src/atompile/reward_steps.py) gives each opening an integer numerator over 16,000,000 for both rewards. The coarse table doubles the original eight-start sum. The fine table keeps the sum over both grids on their intersection. This avoids rounding away half units.

## Selected practice questions

The [240 games](../reports/reward-practice.json) contain exactly two examples for each of the 120 pairs of missing teeth. Across their 3,840 answers, 275,545 of 491,520 starts passed all five loads at the original 20 fs setting. A second calculation read the individual brake masks, decoded the energy measurements and reproduced all 61,440 opening rewards. The SHA-256 of the doubled coarse opening sums as little-endian unsigned 32-bit integers is `d0806e6570f8594dcb385327c1689e27232b6c8b649d425aa1fc99d739386146`.

For the commands above, use `PRACTICE=2a4b031d9beeb9dbcb1445b047ef75c56a2b8951725cde98782364a38b37deea`.

## Continue a supervised pair

Keep the [original training outputs](brake-players.md#train-the-two-roles), including the base and supervised readouts. The [trainer](../src/nanollm/workshop/reward_fit.py) regenerates the full 1,920 original contexts in the original groups before extracting 240 rows for optimization. It compares each hidden block digest, original model readout and supervised readout with the recorded training run. Rebuilding the prefix with different neighbors can affect routing. Both branches use the same recorded supervised distribution as the reference for the KL penalty.

There are 15 paired updates per pass, 120 per branch and seed, and 1,440 across the 12 pairs. The matched schedule presents 23,040 questions to each role in total, with 240 unique practice questions. The model sees only the drawing and options. The reward enters through the policy gradient. For the fixed opponent only, the other player is the original supervised policy throughout.

Use the pinned [GPU training environment](../AGENTS.md#checks). Set `FIELDS` to the SHA-256 of `reports/reward-fields.json`. Keep the continuation and parent in separate folders. A completed branch can be checked on restart. A fresh run writes a receipt with its own timings, so use `record` only when the fit report is absent.

```sh
for phase in preflight train record verify
do
    python scripts/workshop/reward_fit.py "$phase" --fields "$FIELDS" \
        --parent runs/brake-players --output runs/reward-players \
        --checkpoints "$CHECKPOINTS" || exit 1
done
```

The [CPU calculation](../src/atompile/reward_audit.py) starts with the stored digit logits and integer rewards. It reconstructs both policies, their opponents, the losses and each derivative with respect to each digit. It also checks that all four training branches started with identical readouts and saw the same batches.

## Freeze the eight answers

Two groups of 240 drawings use the same prompt and boundaries as [the original game](brake-players.md#reproducibility). First tokenize the new set twice without loading any of the new weights. As a control the same code reconstructed all 7,680 markers and 180,480 tokens on the old questions, in both group orders.

For each drawing, score the base model and 18 designers. Each model returns two logits at each of 16 markers. Subtract the original model's preference for digit 1 over digit 0 from the adapter's preference. Apply softmax across the 16 corrected margins for each seed. Average those probabilities across seeds, round once and pick the first maximum in action order. This yields four new policies and two original ones. Add the local rule and constant answer. Save every answer and the union of chosen wheels, with one separate repeating control. The [reader](../src/atompile/reward_choices.py) checks both traversal receipts against all 291,840 raw scores.

Use the question digest for `QUESTIONS`. After the first loop, set `TOKENS` and `FIT` to the digests of `reports/reward-tokens.json` and `reports/reward-fit.json`. Keep the training folders from the previous section.

```sh
script=scripts/workshop/reward_choices.py
for phase in tokens rebuild
do
    python "$script" "$phase" --questions "$QUESTIONS" --checkpoints "$CHECKPOINTS" || exit 1
done
for phase in predict repeat record verify
do
    python "$script" "$phase" --questions "$QUESTIONS" --checkpoints "$CHECKPOINTS" \
        --tokens "$TOKENS" --fit "$FIT" || exit 1
done
```

## Run the held-out panel

Use the published digest of `reports/reward-choices.json` for `CHOICES`. The [runner](../scripts/workshop/reward_results.py) reopens the original readouts before it queues any test work. It compares all five pass masks, energy sums and trace digests between orders, including a control checked against the original calibration.

```sh
script=scripts/workshop/reward_results.py
for phase in measure repeat record verify
do
    python "$script" "$phase" --choices "$CHOICES" --workers 2 || exit 1
done
```

After publication, use `python "$script" check --choices "$CHOICES" --sha256 "$RESULTS"` with the digest of `reports/reward-results.json`. This checks the public archive without the two local traversal directories.

The [analysis](../src/atompile/reward_results.py) keeps 122,880,000,000 as the denominator for 480 questions, 128 starts, two grids and a million units per grid. For each comparison the numerator has three parts.

- On starts that pass with both designs, subtract the reference credit from the fine self-play credit.
- On newly passing starts, add the fine self-play credit.
- On lost starts, subtract the reference credit.

These terms show how much of a difference comes from the starts the two methods share. They do not isolate a causal effect on efficiency since changing a design can change which starts pass. The seven comparisons use the same resampled question indices. Only the registered comparison against coarse self-play can trigger a positive finding.

## Which drawings are new?

The [480 test questions](../reports/reward-questions.json) cover all 120 pairs of sites. The first is `XY30200132020230`, with the first two teeth left open. Exclude an entire question if any of its 16 possible completions collides with an earlier wheel or another accepted drawing, even after rotation.

| Source of exclusions | Additional rotation classes |
| --- | ---: |
| History before Eight Moves | 317,521 |
| Starting neighborhoods | 14,520 |
| Intermediate and final wheels on the [submitted paths](eight-moves.md#what-did-the-players-build) | 5,405 |
| **Combined** | **337,446** |

Nine candidates had a historical match. A separate reconstruction checked all 7,680 accepted completions against the exclusion set and the balance filter. The [neighborhood comparison](outer-pairs.md) uses the same questions if its training condition holds. Both studies freeze their answers before any new test simulations.

Use `QUESTIONS=35dbe35c93fd9bf56f1c0a31a447c4be7d028d17ce13cc362025bb996e6a9fee`.

The [token record](../reports/reward-tokens.json) contains two groups of 240 drawings with 90,240 nonpadding tokens each. An independent implementation built the complete text of each question, including all 16 ordered markers, and recovered the same prompt, input and query-position digests for both groups. Use `TOKENS=94dd7820dbb48dab2d8ed658714dbf362f82833a5dcee1a9c26becf3f6c5ae69`.

## Play the same question with two rewards

The archive requires both training rewards, the submitted choices and the new motion results. The game reader and tests can be used separately.

The [reader](../src/atompile/reward_pairs.py) lets you give the same action and opening to both versions of a game. For example, install cut 2 at X and cut 1 at Y. Inspect opening 3. How does the decision fare with each training signal?

```python
from atompile import reward_pairs as study

db = study.evidence("artifacts/experiments/reward-pairs")
example = next(study.games(db))
print(example.id, example.drawing)
play = example.play("21", 3)
for method in ("coarse", "fine"):
    row = play[method]
    print(method, row["rank"], row["score"], row["robust"])
    print("At opening 3", row["payoff"], row["regret"])
```

`score` includes failed starts. `payoff` is the mean for the selected opening alone. `regret` is the gap to the best pair of cuts at that opening. Both raw tables use a denominator of 16,000,000 per opening. This leaves room for a half unit on the average of the two fine grids. Divide the total `credit` by 256,000,000 to get the full score.

Use `study.questions(db, "test")` to read just the fresh prompts. Each drawing has eight filed decisions. We simulate their **distinct** completions. An untested completion has no known outcome. Keep the whole drawing together when sampling or splitting. The training questions also appear in the [original training set](brake-players.md).

The [CPU audit](../src/atompile/reward_replay.py) reconstructs both practice tables from energy sums, checks the raw digit scores against both traversal receipts and reproduces the score differences and resampling limits from the public tables.

```sh
python scripts/download_experiments.py reward-pairs
OPENBLAS_NUM_THREADS=1 python -c 'from atompile import reward_pairs as r; print(r.replay(r.evidence("artifacts/experiments/reward-pairs")))'
```

## Use the paired designers

This reader requires the Reward Players archive, which will follow the training, test and replay checks.

Try one drawing with both self-play teams. The [reader](../scripts/workshop/try_reward_players.py) uses saved digit scores on CPU. The 480 indices match the [new questions](#which-drawings-are-new) in order. The two parent policies come from the first Brake Players study.

```sh
export PYTHONPATH=src
tool=scripts/workshop/try_reward_players.py
python "$tool" --index 0 --policy fine_league
python "$tool" --index 0 --policy coarse_league
python "$tool" --index 0 --policy fine_fixed --seed 27010172
python "$tool" --index 0 --policy supervised
```

| Name | Training after the common supervised fit |
| --- | --- |
| `fine_league` | Joint fine credit, adapting rival |
| `coarse_league` | Original 20 fs credit, adapting rival |
| `fine_fixed` | Joint fine credit, frozen rival |
| `coarse_fixed` | Original 20 fs credit, frozen rival |
| `supervised` | No further updates |
| `league` | Original four self-play epochs on all 1,920 training games |

Choose `base` for an unmodified GPT-OSS readout. Only the six three-seed design teams above submitted model decisions in this evaluation. A single seed and the base option are for diagnosis. Divide the output probabilities by `scale` to recover the preference for each action.

For a fresh 16-site drawing, give the 14 known cuts and one X before one Y. Use the same GPU and GPT-OSS checkpoint environment as during training. The four continued policies can each supply an independent inspector. It recommends the opening with the greatest opportunity for improvement.

```sh
python "$tool" --live --checkpoints "$CHECKPOINTS" --drawing X00Y002311200000
python "$tool" --live --checkpoints "$CHECKPOINTS" --drawing X00Y002311200000 --role inspector
python "$tool" --live --checkpoints "$CHECKPOINTS" --index 479
```

The last command replays the original batch against the saved scores. Fresh drawings and inspector suggestions have no filed test verdict. The [full replay](../scripts/workshop/replay_reward_players.py) checks 291,840 digit scores from the unmodified checkpoint and the 18 designers. The [adapter audit](../scripts/workshop/export_reward_players.py) also checks the projections for all 12 inspectors.

## How often does the reward change the answer?

The [practice measurements](../reports/reward-fields.json) cover 240 drawings, 16 completions per drawing and 16 openings per completion. The 5 and 1.25 fs tables required 4,915,200 launches, plus 1,280 on Uniform. A second traversal reproduced all of them. We checked all 61,440 opening rewards independently from the stored energy sums.

| Practice measure | Coarse | Fine |
| --- | ---: | ---: |
| Average over all 16 completions | 0.333147 | 0.302234 |
| Always answer `00` | 0.339778 | 0.305373 |
| Best answer for each drawing | 0.367576 | 0.330368 |

**Only 30 of 240 drawings have the same best answer.** Every winner is unique. The coarse winner finishes in the bottom half on 82 drawings when rescored with fine credit. On average it misses 0.021776 of the best possible fine score. Moving from the coarse test to agreement on both finer grids removes 26,787 passing starts across the 3,840 completions and adds 10,269. The two tests share 248,758 passing starts.

That is room for training to help. The 480 new questions remain separate, and the player comparison still depends on those answers.

## Did the players learn the new signal?

The [four continuations](../reports/reward-fit.json) took 2,083 seconds on the Spark. Across three seeds that amounts to 24 new adapters, 1,440 updates per role and 23,040 presentations per role. We independently checked both players’ gradients and recovered the final practice choices on both grids.

| Designer | Coarse credit | Fine credit | Best fine answer / 240 |
| --- | ---: | ---: | ---: |
| Supervised parent | 0.340478 | 0.307146 | 23 |
| Coarse, fixed opponent | 0.344280 | 0.307241 | 24 |
| Coarse, self-play | 0.344607 | 0.307087 | 20 |
| Fine, fixed opponent | 0.340908 | 0.310894 | 37 |
| Fine, self-play | 0.342031 | 0.311102 | 37 |

The two self-play ensembles chose different cuts on 134 of the 240 practice drawings. The two fine ensembles differed on 29. The model adapted to the reward during training. These numbers cannot establish that it learned a transferable rule or that it needed a changing opponent.

## Which drawings went to the simulator?

The [eight submissions](../reports/reward-choices.json) cover 480 questions. Both model traversals reproduced all 291,840 digit scores. We recovered the answers independently before simulating any of the new choices. The fine self-play team picked `11` on 246 drawings. Coarse self-play picked it on 89. The two self-play teams agreed on 145 of 480 drawings.

The eight methods together submitted 1,593 distinct completions, with one to six answers per question. Six drawings had a unanimous answer. Keeping one control adds a 1,594th wheel, for 2,040,320 launches per traversal.
