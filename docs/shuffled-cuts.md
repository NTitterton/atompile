# Can a designer work with an unfamiliar list?

The [first self-play designer](marker-order.md#does-it-follow-the-cut) lost 403 successful starts when we reversed the cuts. It had always seen the same pairing of cuts, openings and positions during training. Can we remove that shortcut without giving it any more examples?

This [comparison](../configs/shuffled-cuts.json) uses **480 new drawings**. We leave the earlier reversal test closed. It supplies the motivation for this experiment. None of its evaluation drawings or scores enters the training game.

## Move both halves independently

Keep the same 1,920 practice games, GPT-OSS-120B checkpoint, batches, seeds and training schedule as [Brake Players](brake-players.md). The original 18 adapters supply the control. In the new group, give each drawing its own shuffled list. Read a marker such as `23:121/230@04:103=` as two independent offers. The designer can cut `23`, while the inspector can challenge opening 4. Move everything on each side of `@` together.

Use a single Python `random.Random(270102502)`. For each practice row in its original order, shuffle a fresh list of 0 through 15 for the cuts, then another for the openings. Keep these mappings across all epochs, seeds and branches. The reward at displayed positions `i,j` must equal the original reward for the cut at position `i` and the opening at position `j`. Check both players' losses and gradients in physical order.

Train both roles for six supervised epochs. From each supervised pair train for four epochs with a fixed opponent and separately for four epochs with a live opponent. Both groups have 5,040 paired steps, 80,640 presentations per role and 376 unpadded tokens per presentation. At test time recompute the base logits in each batch. Average the three seeds' probabilities and take the earliest maximum after the original rounding. Translate both roles' answers into physical indices before scoring.

## Measure the effect on new drawings

With drawing seed 270102501 take four new questions for each pair of missing teeth. Exclude every rotation in the [previous inventory](three-neighbors.md), the 512 interventions themselves, and any repeated completion among the new questions. Use the original regularity and balance filters. Both groups see three versions.

| View | Cuts | Openings |
| --- | --- | --- |
| Standard | In order | In order |
| Shuffled | Fresh permutation | Independent fresh permutation |
| Mirrored | Shuffled cuts in reverse | Identical to shuffled |

Generate test permutations once with seed 270102503 in test row order. Repeat all model scores in reverse group, batch and model order and publish decisions **before simulating the test drawings**. Measure all 7,680 completions with the 20 fs contact grid. Repeat each measurement in reverse traversal order. A start earns work credit only if all five brakes pass. Compare the same 128 starts for every answer.

The primary comparison is the **shuffled training group's self-play score minus the original group's self-play score on the shuffled view**. Divide the difference in integer credit by 61,440,000,000. Use NumPy `default_rng(270102504)` to sample four paired questions with replacement inside each of the 120 site pairs. Generate 20,000 draws in draw, site pair and question order. Use lexicographic pair order. Report sorted ranks 500 and 19,501 counting from one. Require a positive mean and a positive lower endpoint to claim a benefit under these conditions.

Also report what happens on the standard list. Check whether the designer keeps the same cuts, the same position or neither when going from shuffled to mirrored. Compare all three phases with the base checkpoint, local triples, the constant `00` and the best measured answer per question. Check each inspector's regret against both uniform answers and its own designer. These are secondary comparisons. An improvement on shuffled choices would still leave the question of performance under finer or direct contact forces open.

## Recover the questions and tokens

Use the [source checkout](../AGENTS.md#checks) and the original tokenizer. Starting from scratch, use `draw` once to make `reports/shuffled-cuts.json` and set `PLAN` to its SHA-256. Then use `tokens` once with the same arguments as `rebuild`. To verify a published set run just these commands.

```sh
export PYTHONPATH=src
script=scripts/workshop/shuffled_cuts.py
python "$script" redraw
python "$script" rebuild --plan "$PLAN" --checkpoints "$CHECKPOINTS"
```

The [input check](../src/nanollm/workshop/shuffled_cuts.py) sets aside complete rotations, then matches every rendered token to its position on the original list. Within the 11 tokens of each marker, offsets 1, 3 and 5 move with the cuts. Offsets 7 and 9 move with the openings. The question, separators, rating positions and padding are unchanged. Rebuilding checks the boundaries for both possible next digits on every marker.

The [new questions](../reports/shuffled-cuts.json) exclude 345,638 earlier rotations and check 17,619 unbalanced wheels. Seven proposals overlapped the earlier set. The 7,680 accepted completions are unique up to rotation. Use `PLAN=841de8a1ce2e580d13ada02ae0b9c481eb6578ec2d5135170d5f200323d7620a`.

For example, the first shuffled test marker offers cuts `31` and opening 15. In the mirrored list it offers cuts `01` and the same opening. The first 16 shuffled cuts in order are `31 00 22 21 30 32 02 20 23 10 13 12 11 03 33 01`.

The Spark reproduced the [token inventory](../reports/shuffled-inputs.json) in reverse group order. Across 1,920 training contexts and 1,440 test contexts it contains 1,263,360 nonpadding tokens and 53,760 markers. Use `TOKENS=c3654164d763169ea6f62e168db72f4b84c0eb1b0f3a0f6cafdca2990e5c51cc`.

Shuffling changed the value stored at 489,507 of the 491,520 displayed cells in the training games. Restoring physical order recovers all 491,520 values. Both groups have the same best achievable rewards.

## Run the shuffled training

Use the [Spark training environment](../AGENTS.md#checks). Choose an empty output directory, `MIXED`. The [trainer](../src/nanollm/workshop/shuffled_fit.py) first rebuilds the original plan and the new token groups. It trains with both payoff axes in display order. The second audit moves both sets of predictions, the base scores, supervised anchors and gradients into physical order, then uses the original practice tables. Run `record` only on fresh report paths.

```sh
for phase in preflight train record verify
do
    python scripts/workshop/shuffled_fit.py "$phase" \
        --tokens "$TOKENS" --questions "$PLAN" \
        --checkpoints "$CHECKPOINTS" --output "$MIXED" || exit 1
done
```

The designer and inspector use different permutations. Even if they read the same base logits at displayed position 3, that position can represent a different cut and opening. Restore the positions separately before subtracting the base score from either player's digit margin.

### Did both players train on the intended moves?

The Spark completed 5,040 paired updates in 53.3 minutes. The [training report](../reports/shuffled-fit.json) covers all 42 epochs and all 18 new adapters. Reversing the shuffles recovered every logged loss to within 7.2 × 10⁻¹⁵ and reproduced the gradients exactly. Each adapter contains 331,776 trainable parameters. Across both roles and three seeds, the 18 weight files total 23,906,880 bytes.

On the **1,920 practice drawings**, averaging the three designers’ probabilities and translating the winning markers back into cuts gave these results. The best cut column includes ties. Repeated use of the same drawings and permutations makes these training checks unsuitable for estimating transfer.

| Training | Mean credit | Chose a best cut |
| --- | ---: | ---: |
| Supervised | 0.342192 | 337 |
| Fixed opponent | 0.344138 | 366 |
| Self-play | 0.343992 | 356 |

For the following test use `FIT=caed1f91b341a22a9618121a62b19bb3df9b97371f4d6cdfe5b51e2d5d37d350`.

## Compare both sets of adapters

Set `FIT` to the SHA-256 of `reports/shuffled-fit.json`, `ORIGINAL` to the original Brake Players directory, `MIXED` to the new training directory and `SCORES` to a fresh directory. All 36 adapters and the base checkpoint share the same frozen activations for a group. Score batches of 16 and keep each batch intact when reversing the order.

```sh
tool=scripts/workshop/shuffled_choices.py
for phase in preflight predict repeat record verify
do
    python "$tool" "$phase" --checkpoints "$CHECKPOINTS" --fit "$FIT" \
        --models "$ORIGINAL" --mixed "$MIXED/players" --output "$SCORES" || exit 1
done
```

The [choice reader](../src/atompile/shuffled_choices.py) also works from the portable reports, without the weights. Use `python "$tool" check --sha256 "$PICKS"` with the SHA-256 of `reports/shuffled-choices.json`. It checks all 1,704,960 scores and reconstructs both roles' decisions on every presentation.

### Did the design survive a reversal?

**The self-play designer trained with shuffled lists kept the same physical answer on 71 of 480 drawings.** The one trained on ordered lists kept just five. Both saw the very same test permutations. Reversing the 16 cut pairs leaves none in its original position, so a designer cannot keep both the pair and its place on the list.

| Training | Stopping point | Same cut pair | Same list position | Neither | Same inspector opening |
| --- | --- | ---: | ---: | ---: | ---: |
| Frozen GPT-OSS | Base | 36 | 89 | 355 | 89 |
| Ordered | Supervised | 7 | 120 | 353 | 116 |
| Ordered | Fixed opponent | 9 | 142 | 329 | 198 |
| Ordered | Self-play | 5 | 155 | 320 | 192 |
| Shuffled | Supervised | 75 | 58 | 347 | 124 |
| Shuffled | Fixed opponent | 75 | 59 | 346 | 108 |
| Shuffled | Self-play | 71 | 55 | 354 | 115 |

Changing the cut order moved the inspector’s choice too, even though we left every opening in place. The two roles read the same markers. For the shuffled self-play team the inspector changed openings 365 times. [Separate Cuts](separate-cuts.md) tests how much of the sensitivity comes from reading other markers on the list.

These counts describe consistency. A repeated choice can still perform poorly. We fixed the [20,160 answers](../reports/shuffled-choices.json) before testing these gears. The Spark repeated all 1,704,960 [digit scores](../reports/shuffled-choices.json.gz) in reverse evaluation order. An independent calculation reproduced every decision, with no ties after rounding. Use `caed1f91b341a22a9618121a62b19bb3df9b97371f4d6cdfe5b51e2d5d37d350` as `FIT` and `565b99f548840def055ea71bb8cb2a40e9d531bef2259c47c39ac7c38764eec1` as `PICKS`.

## Measure and score the test drawings

After recording all decisions, use the [indexed contact field](five-brake-design.md) in `FIELDS` and a new directory `TRIALS`. Set `PICKS` as above. The [motion runner](../src/nanollm/workshop/shuffled_gears.py) includes a separate Uniform control. The reported test totals exclude it. The main panel contains 983,040 starts, each with five loads, per traversal. The indexed field uses the same 20 fs step for all starts.

```sh
motion=scripts/workshop/shuffled_gears.py
python "$motion" control --fields "$FIELDS" --workers 2
for phase in measure repeat record verify
do
    python "$motion" "$phase" --fields "$FIELDS" --picks "$PICKS" \
        --root "$TRIALS" --workers 6 || exit 1
done
```

To verify published results use the SHA-256 of `reports/shuffled-gears.json` as `GEARS`. When starting a fresh analysis use `record` once before `verify` in the last command.

```sh
python "$motion" check --picks "$PICKS"
python scripts/workshop/shuffled_scores.py verify --picks "$PICKS" --gears "$GEARS"
```

The [scorer](../src/atompile/shuffled_scores.py) checks both the displayed position and the physical index. The inspector's opening never moves between the shuffled and mirrored lists, so it cannot distinguish the two kinds of retention. The designer’s cut always moves.

## Play a shuffled game

Download [Cut Permutations on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/cut-permutations) to compare the two training lists and three test lists. The manifest SHA-256 is [`45da5e1493c21a11314edb584e7bd5e818b2ff8835e357450b01fc6a50cfad68`](https://huggingface.co/datasets/nicktitterton/atompile/blob/7d1ad31a78201aea07ddcd32d2b88bc2659f54e2/manifest.json). See the [reader and game code](../src/atompile/cut_permutations.py).

Each row of `games` is a physical gear problem. A row in `questions` gives one way of displaying it. Match by `id` within a split. The `cuts` and `openings` arrays translate a displayed marker into its physical meaning. They can give different numbers at the same position.

For example, suppose a designer chooses the third displayed cut. The inspector chooses the eighth displayed opening. Play the two picks, then find the same physical actions on the mirrored list.

```python
from atompile import cut_permutations as study

db = study.evidence("artifacts/experiments/cut-permutations")
game = next(study.games(db, "test"))
original = next(study.questions(db, view="shuffled"))
mirror = next(study.questions(db, view="mirrored"))

a = study.play(game, original, 2, 7)
b = study.play(game, mirror, 13, 7)
assert a == b
print(a["word"], a["robust"], a["score"], a["opening"], a["regret"])
```

All indices start at zero. The physical cut at index `j` fills X and Y with the digits given by `divmod(j, 4)`. A designer earns the average work credit across its 128 starts. The inspector earns the gap to the best choice for that opening. `robust` counts starts passing all five loads. The paired test compares the means of all 480 questions.

For one blind attempt, give the participant just one presentation from `questions`. Open the other tables after recording a submission. The two training views share their entire set of physical outcomes, which is also the training split from [Five Brakes](five-brake-design.md#try-a-two-cut-game). Never move another presentation of a training question to a test split.

```sh
python scripts/download_experiments.py cut-permutations
python -c 'from atompile import cut_permutations as study; print(study.replay(study.evidence("artifacts/experiments/cut-permutations")))'
```

The [table replay](../src/atompile/permutation_replay.py) on CPU reconstructs both practice orders, all digit readouts, decisions, test scores and paired intervals. It uses the registration and measurements included with the tables.


## Try the shuffled players

Download [Shuffled Players](https://huggingface.co/nicktitterton/nanollm/tree/shuffled-players) to compare both roles over three lists or try a new drawing. The manifest SHA-256 is [`4e145d2c0446ca69e7d089fab70d7ec89897944a11cc2fe8eacfb8fbd5e15592`](https://huggingface.co/nicktitterton/nanollm/blob/1fa3cfb1cdf8f2cc7aad546e432566785a7f604e/manifest.json).

```sh
python scripts/download_experiments.py shuffled-players
```

Keep the drawing fixed. First change how the team was trained. Then reverse the cut list. The [command](../scripts/workshop/try_shuffled_players.py) can recover either role from the saved digit scores on a CPU.

```sh
export PYTHONPATH=src
tool=scripts/workshop/try_shuffled_players.py
python "$tool" --index 479 --policy original-league --view shuffled
python "$tool" --index 479 --policy mixed-league --view shuffled
python "$tool" --index 479 --policy mixed-league --view mirrored
python "$tool" --index 479 --role inspector --view mirrored
```

The `policy` names combine the training lists (`original` or `mixed`) with the stopping point (`supervised`, `fixed` or `league`). `base` reads the unmodified checkpoint. Choose one of the three seeds with `--seed` or omit it for the ensemble. The `view` controls the displayed list at inference. For an ordered list, use `--view standard`.

`marker` and `probabilities` use display order. `physical` and `physical_probabilities` refer to the actual cut or opening. Each probability is an integer in trillionths. For a tie use the first highest marker on the displayed list, even when another option has a smaller physical index. These probabilities express the policy's preferences.

For live inference use the CUDA environment and the same unmodified checkpoint. A new drawing uses the option maps from test row zero. The other 15 rows in that batch come from practice. For a recorded drawing the live path requires an exact match to the saved logits for all requested models in its entire batch.

```sh
python "$tool" --live --checkpoints "$CHECKPOINTS" --index 479 --role inspector --view mirrored
python "$tool" --live --checkpoints "$CHECKPOINTS" --drawing X00Y002311200000
```

[Replaying all six groups](../scripts/workshop/replay_shuffled_players.py) uses the original 480 drawings in each of the three presentations. It checks 1,704,960 digit scores across the original checkpoint and all 36 adapters. The [table reader](#play-a-shuffled-game) checks the corresponding physical outcomes.

## What did the complete panel measure?

At 20 fs, 550,277 of 983,040 starting states passed all five brakes. The 7,680 wheels averaged 0.332536 work credit. Uniform passed its usual 79 of 128 starts. Both orders agreed on every observation, including the control. The monitoring connection dropped, but both traversals had completed on the Spark. We checked all saved batches and separately recovered the pass totals and scores from the [compressed measurements](../reports/shuffled-gears.json.gz).

Use `GEARS=158db4860d9bcc9b2a1b40b416861d815ca166751aceea0cacb612b5e38caaf6` for the [panel](../reports/shuffled-gears.json). We will reuse it for the [independent markers](separate-cuts.md) because every possible completion was tested, irrespective of any policy’s choices.

## Did training on shuffled lists help?

**The gain was too small to separate from variation across drawings.** On new shuffles, the self-play team trained with shuffling earned 0.336005 mean work credit against the original team’s 0.335171. It gained 53 passing starts over 61,440. Higher scores on 231 drawings and lower scores on 208 left 41 ties. The paired 95% interval for the gain of +0.000834 ran from −0.001225 to +0.002874, missing the [registered criterion](#measure-the-effect-on-new-drawings).

| Designer | Standard | Shuffled | Mirrored | Passing starts on shuffled |
| --- | ---: | ---: | ---: | ---: |
| Original GPT-OSS | 0.333343 | 0.333561 | 0.335399 | 34,453 |
| Ordered training, supervised | 0.337464 | 0.333614 | 0.333205 | 34,453 |
| Ordered training, fixed | 0.337311 | 0.335395 | 0.333560 | 34,568 |
| Ordered training, self-play | 0.337151 | 0.335171 | 0.333861 | 34,552 |
| Shuffled training, supervised | 0.337760 | 0.335754 | 0.337426 | 34,591 |
| Shuffled training, fixed | 0.337717 | 0.336129 | 0.337534 | 34,612 |
| Shuffled training, self-play | 0.337262 | 0.336005 | 0.337655 | 34,605 |

The constant `00` action scored 0.337271. The local triples rule scored 0.339387 and passed 34,833 starts. Choosing the best measured answer after the fact would have earned 0.367485. On shuffled lists the self-play designers found a maximum on 35 and 37 of the 480 drawings, respectively.

Shuffling did change the behavior under reversal. The shuffled self-play team kept the same cuts on 71 drawings, up from five for the ordered team. It still changed the answer on 409. The inspector’s opening paired with each cut also changed. The [separate-marker study](separate-cuts.md) includes a reversal that keeps those pairs intact.

On the shuffled view, self-play inspectors trained with shuffling earned 0.140335 mean regret against uniform choices and 0.135983 against their own designer. The original inspectors earned 0.131480 and 0.131421. More regret means a better challenge. The two newly paired games include different designers, so this is only a descriptive comparison. The [cross-inspection test](cross-inspection.md) holds the designers fixed.

The [full results](../reports/shuffled-scores.json) include all three presentations. A separate calculation from the launch records verified the physical rewards and all 20,000 resampled differences. The scores apply to the 20 fs contact fields.

The [separate attention comparison](separate-cuts.md#does-separating-the-answers-help) uses the same training permutations, questions and simulated answers. Separating the markers gained 158 passing starts for the self-play designer on the shuffled view.

In [cross-inspection](cross-inspection.md#what-carried-over-to-a-new-opponent), the changing opponent gave no clear improvement over a frozen designer when challenging players from another training run.
