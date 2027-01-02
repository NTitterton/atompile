# A designer and an inspector for a gear under five loads

The [designer](five-brake-design.md) completes a drawing with two missing teeth. A second player chooses which of 16 openings to challenge. Both are adapters on GPT-OSS-120B. The [protocol](../configs/brake-players.json) keeps the questions, inputs, amount of training and endpoints fixed across three seeds. The test compares designs chosen from the drawing alone.

## What does the model see?

For a wheel with missing cuts at sites 0 and 1, the rendered question starts with this text. The numbers are zero-based.

```text
Design a 16-tooth carbon gear. Given rim X Y 0 0 0 0 0 0 0 0 0 0 0 0 0 0, fill X at site 00 and Y at site 01. Each cut is 0 to 3. Maximize uniform work per input over 128 starts. Score zero for any start that fails one of five brake settings.
Each option shows XY and both new triples. The rival tests the opening after @, with 4 and 5 marking X and Y in that triple. Rate 1 to select, 0 to skip.
```

Then come 16 markers. The first two are ` 00:000/000@00:045=` and ` 01:001/010@01:450=`. If the designer chooses the second answer, the new rim is `0100000000000000`. If the inspector chooses that marker, it tests opening 1, whichever design the first player chooses. The three digits after each site show its left neighbor, itself and its right neighbor. For a proposed action, update both cuts before reading the triples. The opening sees the original blanks.

The [encoder](../src/nanollm/workshop/brake_tokens.py) checks the digit boundary after every marker. Each context has 376 tokens plus eight padding positions. Read the next-token logits for 0 and 1 at each equals sign. No answer or score enters the prompt. Each player gets a different set of low-rank updates to the attention projections in the last decoder block. All earlier layers and the vocabulary projection stay fixed.

For each marker compute the logit for 1 minus the logit for 0. Subtract the same difference from the unmodified model **on exactly the same batch**. Apply softmax to the resulting 16 values. A zero adapter therefore starts uniform. Separately, the unmodified model competes using its raw logit differences. The three-seed policy averages probabilities before choosing its highest-rated marker.

## What is the inspector trying to find?

An impossible opening gives the designer zero regardless of its choice. Pointing at it teaches the designer nothing. Instead the inspector earns the difference between the best feasible result at its opening and the result of the actual proposal.

For each question, [recover](../src/atompile/brake_tasks.py) a 16 by 16 table from the training launches. Each row is one possible answer, each column one opening. A cell is the mean reward over eight starts. One start earns credit only after passing all five brakes. In a second table subtract each cell from the maximum in that column. This gives avoidable loss, also called regret.

1. **Supervised learning.** Use six passes through the 1,920 drawings. The designer learns a distribution favoring high mean scores over openings. The inspector learns one favoring high mean regret over actions. The two target distributions use softmax temperatures of 0.008 and 0.045, respectively.
2. **Fixed opponents.** Restore both supervised players. Give each four more passes against the other player's frozen supervised distribution. Both policies can train, but neither sees the other's updates.
3. **Self-play.** Restore the same supervised players and use the same four passes in the same order. Now both face their current opponent before either updates. Both branches start fresh AdamW optimizers.

In both branches the designer faces uniform openings 75% of the time and the opponent's distribution 25%. The inspector faces uniform actions 25% of the time and the opponent's distribution 75%. The [training code](../src/nanollm/workshop/brake_game.py) computes the exact expected rewards under those mixtures, with a separate policy gradient for each player. This is a finite game with a precomputed simulation table. Each branch penalizes movement from the supervised distribution with a KL penalty of 0.004 for the designer and 0.008 for the inspector. Multiply each regularized objective by 20 before calculating gradients. The [independent reader](../src/atompile/brake_review.py) calculates the derivative with respect to every digit logit directly.

## What would self-play add?

Use each designer's highest-probability answer on 480 new random questions and compute its mean score over **uniform** openings. The primary result is the difference between the self-play and supervised ensembles. The fixed-opponent branch tests whether additional updates alone could explain an improvement. Report wins, ties and losses. For a sensitivity interval resample the four questions within each pair of tooth positions 20,000 times, keeping each question's methods together. Shared physics and shared parent geometry limit extrapolation.

Additional controls choose 00, the best training answer overall, the best answer for the two positions or an answer from a fitted local rule. For that rule count occurrences of each of the 64 three-tooth sequences around the rim. Subtract the within-question means of the counts and the credits, then fit a least-squares model with ridge penalty 16. The last two references average the 16 actions uniformly or pick the best answer with hindsight. Report the 120 questions around the repeating gear separately.

A [separate comparison](matched-cuts.md) keeps the positions of both missing teeth fixed and switches the answers between the four test drawings for that pair. This checks whether the other 14 cuts affected the choice in a useful way.

The [finer field check](fine-cuts.md) holds the answers fixed and remeasures all four designers’ selections at 5 and 1.25 fs. It covers both trained controls, self-play and the fitted local rule.

## Reproducibility

The prefix sees groups of four. Five groups of 384 training contexts, two of 240 test contexts and one of 120 repeating contexts fix the outer order. The final layer sees batches of 16. The final repeating batch has eight. Reverse group order and player order for the second evaluation, keeping the examples together inside every group. Require identical unrounded logits. [First Miss](first-miss.md#why-preserve-the-groups) illustrates why changing group membership would test something different.

The [training matrix](../src/atompile/brake_tasks.py) uses little-endian unsigned 32-bit integers in question, action and opening order. Divide each value by 8,000,000 to obtain a payoff. The base64 data cover training only. Set `DESIGN` and `TRAINING` to the SHA-256 digests of `reports/brake-drawings.json` and `reports/brake-training.json`. The tokenizer is from the pinned checkpoint. Verify the tokens and controls separately.

```sh
prepare=scripts/workshop/brake_tokens.py
python "$prepare" retokenize --design "$DESIGN"
python "$prepare" rebuild --design "$DESIGN" --training "$TRAINING"
```

On fresh output paths use `tokens` and `tasks` before the two verification steps. All three panels use the same grammar. The [data contract](../src/atompile/brake_players.py) identifies each source, the step counts and the deterministic schedule.

## How much room was there to learn?

The [training games](../reports/brake-tasks.json) contain 1,920 questions, each with 16 possible answers and 16 possible opening challenges. All 1,920 had a unique answer with the highest score across openings. Filling the two blanks at random gives an expected training score of 0.333569. Always filling them with `00` gives 0.339396, the best constant answer. Choosing the highest-scoring answer separately on each training question gives 0.368659. These are summaries of the training table, before learning.

The hard starts differ sharply by motor. Of 1,966,080 starts per motor, 1,925,973 (97.96%) passed every brake at prescribed speed and 280,195 (14.25%) under torque. For reverse starts under torque from rest, only 29,240 of 491,520 (5.95%) passed. Within the 16 answers to one question, between 23 and 61 of the 128 individual starts changed their five-brake pass flag, averaging 39.85. Work and supply can still change when the pass flag stays the same.

A separate calculation decoded each five-mask record and its energy sums, used integer division for the millionth rounding, then reconstructed all 491,520 designer and inspector payoffs. The resulting 1,966,080 bytes matched the [matrix](../src/atompile/brake_tasks.py) exactly. SHA-256 `0e22e4ce74882f758bc3bcfc14d5579fbd28e9284626460594ba0e6ee215fed8`.

## Train the two roles

Use the pinned [GPU environment](../AGENTS.md#checks). Set `CHECKPOINTS` to the parent of the local GPT-OSS checkout. Use the SHA-256 values for `reports/brake-tasks.json` and `reports/brake-tokens.json` for `TASKS` and `TOKENS`. Use fresh, separate directories for the model and readout records. The CPU preflight first reconstructs the training table and prompt positions.

```sh
for phase in preflight train verify
do
    python scripts/workshop/brake_fit.py "$phase" \
        --tasks "$TASKS" --tokens "$TOKENS" --checkpoints "$CHECKPOINTS" \
        --output runs/brake-players --scores runs/brake-training-scores
done
```

The `verify` step checks an existing receipt against its own files and timings. For a new run without the published fit report in place, use `record` before `verify`. A new run need not use the same time. Training reloads the adapter pair saved for each finished phase and requires it to reproduce all its original final scores before advancing.

The [trainer](../src/nanollm/workshop/brake_fit.py) stores 331,776 trainable parameters per player. Each seed has three pairs of adapters, giving 18 adapters in total. At 120 paired updates per epoch there are 5,040 paired updates over all seeds and stages. Each update changes both players once. The supervised stage sees 1,920 distinct prompts regardless of how many epochs it runs.

The [CPU audit](../src/nanollm/workshop/brake_audit.py) checks the two branches started at the same scores, verifies model and raw-output digests and reconstructs all 80,640 training decisions per role. It compares objective values and digit derivatives with automatic differentiation. It checks parameter gradient norms for validity. Recreating the parameter gradients themselves requires the language model.

## What training changed

The [record of the fit](../reports/brake-fit.json) covers 5,040 updates for each role, using 80,640 presentations of 1,920 practice questions. We trained a designer and an inspector together on one DGX Spark. It took about **50.5 minutes** including the shared prefix calculation, with no paid cloud jobs. Each of 18 saved adapters has eight arrays containing 331,776 trainable parameters altogether. This is a small update on the last attention block of GPT-OSS-120B.

The two continuation runs started from the same supervised weights for each seed and used the same example order. After saving, each model reproduced all its final practice logits on reload. We reconstructed the losses and derivatives on the CPU for every training example and step. The maximum discrepancies were 8.0 × 10⁻¹⁵ for the recorded quantities and 1.8 × 10⁻¹⁵ for derivatives with respect to digit scores.

### What would each designer actually choose on its practice drawings?

| Policy | Mean under its distribution | Mean for first choice | Optimal choices out of 1,920 | Different pairs used |
| --- | ---: | ---: | ---: | ---: |
| Frozen GPT-OSS-120B | 0.333834 | 0.335135 | 142 | 16 |
| Supervised | 0.335330 | 0.340790 | 278 | 15 |
| Fixed opponents | 0.339101 | 0.342577 | 282 | 12 |
| Self-play | 0.339059 | 0.342446 | 278 | 12 |

The first numerical column weights all 16 scores by the final probabilities. The second uses the single most probable answer. The last two count how often that answer was optimal on the drawing and how many of the 16 answer codes appeared. For the fitted methods, average the probabilities across the three seeds before choosing. The score if we could always take the best action is 0.368659.

Self-play changed 937 of the supervised choices. It matched the fixed-opponent method on 1,688 of 1,920 questions. Both continuations improved on supervision in practice score, and the fixed-opponent method finished 0.000130 ahead of self-play. These are decisions from the saved checkpoints on familiar questions. The training log instead averages probabilities during the updates. Only the unseen cases test transfer.

We reconstructed these practice choices directly from saved binary32 scores, using the training matrix for credit. The sum of the self-play credits was 84,159,616,565, with a divisor of 245,760,000,000. The adapter weight files together contain 23,906,880 bytes.

## Commit the proposed machines before testing

The [inference runner](../src/nanollm/workshop/brake_players.py) first replays the original five training groups, checking the frozen activations, unmodified scores and each adapter's final logits. It then scores both evaluation panels. The second evaluation visits the repeating wheels first, reverses the test groups and reverses the player order. Both traversals preserve membership within groups. These checks compare 1,167,360 digit scores with the saved training tensors and 364,800 between the two evaluations.

The [CPU reader](../src/atompile/brake_choices.py) recovers probabilities at 50 decimal digits of precision and records them in trillionths, using nearest-even rounding. Average the seeds before rounding. In a tie choose the earliest marker. The inspector returns an opening from 0 through 15. The designer returns the two cut digits.

To choose one design for direct evaluation, look only at the self-play ensemble's winning answers on the 120 repeating drawings. Discard 00 answers. Take the remaining answer with highest recorded probability. Break ties by lexicographically smallest completed drawing and then earliest pair. If no answer remains, keep the original wheel. A high probability means this player prefers the change. Only the separate motion test can establish whether it helps.

```sh
vote=scripts/workshop/brake_players.py
for phase in predict repeat verify
do
    python "$vote" "$phase" --tasks "$TASKS" --fit "$FIT" \
        --models runs/brake-players --checkpoints "$CHECKPOINTS" \
        --output runs/brake-predictions
done
python "$vote" check --tasks "$TASKS" --picks "$CHOICES"
```

Use the digests of `reports/brake-fit.json` and `reports/brake-players.json` for `FIT` and `CHOICES`. For fresh outputs, run `record` before `verify`. The last command reads the released scores without loading the model. Files ending in `.json.gz` contain gzip-compressed JSON. Each value under a group and player in the predictions archive is a base64 array of little-endian binary32 values in drawing, marker and digit order.

### Which answers changed?

The [filed choices](../reports/brake-players.json) cover all 480 random and 120 repeating questions. A second traversal on the Spark reversed group and model order. The [raw scores](../reports/brake-players.json.gz) matched exactly across all 364,800 held-out values. The training check also recovered 1,167,360 scores from the original fit. Reconstructing the softmax and ensemble decisions separately reproduced all 15,000 neural decisions and 2,400 controls.

The table counts how often a second designer gave the **same answer as self-play**. These agreements require no motion measurements.

| Comparison | Random, out of 480 | Repeating, out of 120 |
| --- | ---: | ---: |
| Supervised | 246 | 53 |
| Fixed opponent | 429 | 108 |
| Frozen GPT-OSS | 46 | 5 |
| Local rule | 107 | 31 |
| Position rule | 61 | 14 |
| Always 00 | 82 | 31 |

On the random questions the self-play designer used 11 of 16 possible answers. Its most common choice was `01` on 127 drawings. The self-play inspector challenged 11 of the 16 openings and agreed with the supervised inspector on 246 questions.

Of the 120 repeating questions, 89 give a nonzero winning answer. The [filed rule](#commit-the-proposed-machines-before-testing) selects drawing `1000000000010000` from question 10 (counting from zero), answer `11` and recorded probability 0.565119907. It changes tooth 0 and tooth 11, counting around the rim from zero. The probability records the policy's preference. Testing the wheel requires a separate direct calculation.

## Read the test result

Compare the policies by question. Rank 1 means no allowed answer earns more credit. If multiple answers share the highest credit, each has rank 1. The result separates unique wins from ties for best. It also reports total robust starts, the gap to the best possible answer and how often two policies give identical answers. The uniform reference uses the mean of all 16 actions, including ties. The hindsight reference chooses the earliest of the highest-scoring actions.

For each of the three designer ensembles, compute avoidable loss at the opening each inspector selected. Report that loss alongside the mean over openings and the highest achievable loss for that design. A large loss means the inspector found an opening where another feasible cut would have worked better. Absolute difficulty can remain high even when avoidable loss is zero.

The [scorer](../src/atompile/brake_results.py) keeps integer totals through resampling. It uses NumPy PCG64 with seed 27010174, in lexicographic pair order and original question order within each pair. Each resample draws four questions per pair independently with replacement. The 2.5th and 97.5th percentiles use linear interpolation. The published digest covers the 20,000 unsorted sums in signed little-endian 64-bit integers. The repeating-rim transfer panel reuses physical designs across questions and has no resampling interval.

```sh
python scripts/workshop/brake_results.py verify --tasks "$TASKS" --votes "$CHOICES" \
    --test "$TEST" --rims "$RIMS"
```

For `TEST` and `RIMS` use the SHA-256 digests of `reports/brake-test.json` and `reports/brake-rims.json`. On fresh outputs use `record` before `verify`. These scores concern the [coarse screen](five-brake-design.md#does-the-screen-get-the-right-starts). The engineering comparison uses separately measured direct motion.

## Did the players improve on new wheels?

**Self-play gained 0.001662 over supervision on the 480 random questions at 20 fs.** It won 130, tied 246 and lost 104. The paired 95% sensitivity interval was +0.000360 to +0.002995. This comparison holds the parent weights and inputs fixed. It includes the effect of doing four additional passes.

**The lead shrank at finer settings.** On the [same choices at 5 and 1.25 fs](fine-cuts.md#does-the-advantage-survive), self-play earned 0.306770 and supervision 0.306515. The paired range for the difference included zero. Of 234 decisions where the designs differed, 107 switched winners.

Training against a **fixed** opponent yielded almost the same result. The difference between the two game branches was +0.000011 for self-play. They agreed on 429 answers. Of the 51 remaining questions, self-play won 24 and lost 27. The extra passes helped relative to stopping at supervision. These data give little reason to attribute that gain to changing the opponent.

| Designer | Score | Robust starts out of 61,440 | Best of 16, out of 480 |
| --- | ---: | ---: | ---: |
| Frozen GPT-OSS-120B | 0.336025 | 34,645 | 29 |
| Supervised | 0.337561 | 34,734 | 37 |
| Fixed opponent | 0.339211 | 34,835 | 37 |
| Self-play | 0.339223 | 34,837 | 39 |
| Always 00 | 0.339049 | 34,821 | 41 |
| Pair of positions | 0.339066 | 34,852 | 39 |
| Local triples | **0.341050** | **34,964** | **46** |
| Best answer in hindsight | 0.368643 | 36,832 | 480 |

The local rule, fitted using only the training questions, beat self-play on 214 drawings and lost on 159. Both chose the same cuts on the other 107. A uniform draw over the 16 choices has mean 0.333988. The best answer in hindsight uses all 16 outcomes on each question and represents the ceiling for this game.

An inspector can also learn something useful. Against the self-play designs, the self-play inspector exposed 0.145181 mean avoidable loss. Uniformly chosen openings would expose 0.129063. The fixed-opponent inspector found 0.145849. With access to every measurement an inspector could find 0.276713.

On the separate **120 repeating-wheel questions** the order changed. Supervision scored 0.401247, fixed opponents 0.400002, self-play 0.399902, local triples 0.390435 and frozen GPT-OSS 0.382656. Those 120 questions count possible sites around a single gear. They reuse physical designs, so we keep them out of the interval.

The [full report](../reports/brake-results.json) includes all seeds, ranks, inspectors and control policies. A separate calculation on the Spark rebuilt the outcomes from the five bit masks and the energy sums, then reproduced the 20,000 paired draws. Use `TEST=debe4d9a2edfbacc4c4a3efbf95cc2d8cbd6c70ca46fd75c1f8217f5561ba004` and `RIMS=91806afdd368a3e5bba3ab821509654ebc3c5169e9de48161e4bd898d3adeab0` to [verify the report](#read-the-test-result).

These measurements use the 20 fs field. The [finer test](fine-cuts.md) keeps the submitted answers and changes the simulation settings. Passing more starts can increase the score even if the work fraction on shared starts stays the same.

## Enter either role without a model

The [Two Cuts example](../examples/benchmark/README.md#two-cuts) exports both sets of questions and checks responses with standard Python. Give the designer only the incomplete drawing and ask for two digits. Give the inspector the same incomplete drawing, independently, and ask for one opening. Save submissions before reviewing the motion results.

The standalone question files describe the task in ordinary language. The training run uses the marker format above, where each answer and each opening have their own logit pair. The two interfaces share the drawings and scoring rules.

## Did every choice get a clean token boundary?

Yes. [Two passes through the tokenizer](../reports/brake-tokens.json) recovered the same 947,520 unpadded tokens and 40,320 marker positions. Adding a 0 or a 1 at every marker left all preceding tokens unchanged. The next IDs were 15 and 16 respectively. Each drawing used 376 positions plus eight padding tokens.

The training split has five groups of 384 drawings, the test split two of 240, and the repeating-wheel split one of 120. The final decoder block runs on 16 drawings at a time, except that the last repeating batch contains eight. Keep those group boundaries for exact replay. Both players and all adapter states use the same groups as the unmodified model.

## Ask the players about a wheel

Download [Brake Players](https://huggingface.co/nicktitterton/nanollm/tree/brake-players) to replay filed choices or ask the model about another wheel. The verified manifest SHA-256 is [`82810802d0033bf156c696d5ad0c55ae8c61b0b0071e2c9956d7e1038894aa19`](https://huggingface.co/nicktitterton/nanollm/blob/505bf7852e73ea901b3186c2dfe9d05c02c22c1f/manifest.json).

```sh
python scripts/download_experiments.py brake-players
```

In a project checkout the [command](../scripts/workshop/try_brakes.py) can read the recorded decision for any drawing. This path works on CPU using the raw model logits in the archive. Try the last repeating-wheel question, which has X and Y at positions 14 and 15.

```sh
export PYTHONPATH=src
tool=scripts/workshop/try_brakes.py
python "$tool" --split repeat --index 119
python "$tool" --split repeat --index 119 --policy supervised --seed 27010171
python "$tool" --split repeat --index 119 --policy base
```

The default `league` policy averages the three self-play seeds. `fixed` selects the same number of additional updates against frozen opponents. `supervised` stops after supervision. Give a seed for an individual adapter pair. The unmodified `base` predicts a design only.

Use `--live` with the [CUDA environment](../AGENTS.md#checks) and the registered GPT-OSS-120B checkpoint. If you give a published index the script runs the original final-layer batch and compares every raw digit logit before showing the result. This check includes the other examples in the batch. Digests are specific to the original numerical stack.

```sh
python "$tool" --live --checkpoints "$CHECKPOINTS" --split repeat --index 119
python "$tool" --live --checkpoints "$CHECKPOINTS" --drawing X00Y002311200000
```

A custom drawing takes 14 digits from 0 through 3 and two blanks in the order X, Y. The [inference code](../src/nanollm/workshop/brake_duel.py) places that drawing first in a full batch with 15 distinct training drawings. It obtains the frozen and adapted logits on this batch. The fillers are separate sequences. No training labels appear in the prompts.

Read `designer.answer` as a pair of cuts, `designer.completed` as a gear and `inspector.opening` as a proposed challenge. Both roles act from the same incomplete drawing. Divide the 16 probabilities by `scale` to recover the policies. The values quantify action preferences. Only a simulation can establish whether a proposed wheel clears the balance and motion checks.

The [package builder](../scripts/workshop/export_brake_players.py) keeps each of the 18 adapters separate. The [replay](../scripts/workshop/replay_brake_players.py) checks all 1,532,160 raw scores across training and evaluation. Each stored adapter goes with its own `adapter_config.json` and a matching base revision. Model and data release identifiers are independent.

### Where a different answer matters

On the 1,920 practice drawings, changing the cuts could change pass or fail on 76,516 of the 245,760 starts. [Compare the two motors](drive-modes.md) and see how to separate new passes from improvements in work on starts both choices handle.

## Train a pair of players without a checkpoint

[Play Two Cuts in PettingZoo](../examples/benchmark/README.md#play-two-cuts-in-pettingzoo) using just the 4.3 MB practice export. The default rewards average the same mixtures used for the GPT-OSS designers and inspectors. Select `opening` to see how much the wheel earned and how much a different choice could have earned on a particular challenge.

## Let the designer choose every tooth

[Eight Moves](eight-moves.md) uses the same policies on 120 new starting drawings. After each choice, cover two different sites. Compare the completed rims with the local rule and a version in which the designer makes all eight decisions independently on the original wheel.

## Do the training rewards matter?

[Compare self-play at two resolutions](reward-steps.md) by starting at the same supervised checkpoints. The paired study will change how 240 practice games are scored and take the resulting policies to 480 new drawings.

[Replay or grade a submission](../examples/benchmark/README.md#score-a-pair-and-check-the-built-in-competitors) with standard Python. The scorer works from the masks and energy records on both panels. Use the random questions for the primary comparison.

## Does each choice suit its own drawing?

[Exchange answers between drawings](matched-cuts.md#how-much-did-the-right-drawing-help) with the same two missing positions. The gain for keeping the intended assignment was 0.001414 for self-play and 0.003258 for the local rule. They used different answers on the same number of site pairs.

[Compare your own choices](../site/README.md#compare-your-cuts) with the frozen model, trained teams and rules. The viewer uses the same measured outcomes and lets you check each opening.

[Reversing the cuts](marker-order.md#does-it-follow-the-cut) cost self-play 403 successful starts with all five loads. Only 3 of the 480 physical answers stayed the same. This uses the original drawings and changes just the order of part of the input.

[Separate the two motors](drive-modes.md#which-drive-accounted-for-the-change). Torque accounted for 96 of the 103 extra successful starts at 20 fs. The difference on that motor fell to two at the finer settings.

## Follow one live answer into the simulator

We ran the public example above on the Spark and [saved the response](../reports/brake-example-answer.json) before looking at the physics for this example. The self-play ensemble filled both blanks with 1, giving `1001002311200000`. The inspector selected opening 11 out of the 16 possible openings, numbered 0 to 15. The model assigned the chosen pair 36.01% of its design probability. This is a preference over the 16 alternatives. It does not estimate the chance the gear works.

For this worked example, compare all 16 completions. Test each on the same 128 starts and all five brakes. Rank them twice, first with 20 fs steps, then by mean work credit at 5 fs and 1.25 fs on the intersection of their successful starts. Keep the zero scores for failures. At opening 11 check how much extra credit a different pair could have earned. Show the largest such opportunity over all openings as well. We chose the prompt to demonstrate the reader. This single drawing does not enter the held-out comparison.

### How the two players did

[Try every pair in the gallery](../site/README.md#which-cut-wins). Open your own simulation in the same viewer, or download the data for an individual start.

**Pair 00 won at both resolutions.** The team's pair, 11, moved from tenth to third out of 16 even though its own work credit fell. Five of its previous successes dropped out and three other starts came in. A competitor like 32 lost 13 and gained two. A higher rank can reflect what happened to the other gears.

| Grading rule | Starts for 11 out of 128 | Credit for 11 | Rank | Starts for 00 | Credit for 00 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 fs | 71 | 0.334395 | 10 | 78 | 0.384761 |
| Both 5 fs and 1.25 fs | 69 | 0.319615 | 3 | 75 | 0.362813 |

The inspector found the largest opportunity on the 20 fs screen. At opening 11, changing from 11 to 00 raised mean credit there by **0.344471**. With both finer checks the best cut at that opening became 20, worth an extra **0.228717**. Opening 9 had more room to improve, **0.341644** with 00. A cut that works well at the opening the inspector picked can still do worse overall. Pair 20 averaged just 0.297898 across all starts in the fine comparison.

The Spark [recorded all 16 alternatives](../reports/brake-example.json) and repeated the 30,720 launches in reverse order. An independent calculation from the masks and energy sums agreed on every opening. To see the scores without running a model or simulator, use the saved example in a checkout.

```sh
PYTHONPATH=src python scripts/workshop/play_brakes.py --check reports/brake-example.json --table
```

### Try your own two missing teeth

Run the [CPU comparison](../scripts/workshop/play_brakes.py) in the checkout with `PYTHONPATH=src`. For a new simulation, prepare the [indexed fields](indexed-motion.md) once in `runs/indexed-motion` or supply `--fields`. Use `--prediction` for a saved result from `try_brakes.py`. A dash accepts a single JSON response on standard input. Without a model, enter your own cut pair and, optionally, an opening. Each example below is independent.

```sh
game=scripts/workshop/play_brakes.py
python "$game" --drawing X00Y002311200000 --answer 11 --opening 11
python "$game" --prediction reports/brake-example-answer.json --fine --output scores.json
python "$game" --check scores.json --table
```

The default screen runs all 16 alternatives with a 20 fs integration step. The `--fine` flag also runs the full fields at 5 fs and 1.25 fs. Both commands rerun the Uniform control and check every mask, energy sum and trajectory digest in reverse order. The output file preserves enough detail to [rescore the options](../src/atompile/play_brakes.py) without launching the simulator. The `--check` command needs the checkout and NumPy. Use a fresh filename when recording a new result.

The rank is one plus the number of better scores. Exact ties share a rank. The opening gain is the best alternative’s credit at the specified opening minus the proposed pair’s credit there. Each of the 16 openings has two motors and four initial conditions. For the fine comparison, a start earns the average of both credits only when it passes all five brakes at **both** time steps. Failed starts keep their zero in both denominators.

In [the fine-grid comparison](eight-moves.md#can-self-play-beat-the-local-rule), feedback from the previous edits helped. The local rule still passed 144 more starts than the self-play policy over the 120 complete rims.
