# Would a stronger opponent teach the model to make a better gear?

The [learned testers](load-incentives.md#did-anything-change-when-the-top-choice-stayed-the-same) used information from the prompt but favored one load throughout training. Their distributions left room for an opponent that knew all the trial results. We can give such an opponent to the designer **during training** and send the designer out alone.

Use the same [single additional measurement](pair-trial.md) on the same gear. Choose one of 432 pairs of nearby teeth to change. Across eight signed loads, keep the revised gear only if its worst squared torque error falls below the incumbent’s. The incumbent comes from 49 measurements and another 648 pairs whose effects can be added exactly. The model sees the original measurements and summaries of that calculation.

## Change one part of the game

Keep the supervised GPT-OSS-120B weights and the physical prior for each of three seeds and [two prompts](load-feedback.md). Restore the same starting state independently for each branch. Use six more epochs in the same order, at the same learning rate, with the same forward KL penalty of 0.025 to the supervised probabilities. Use all 1,024 training requests, including those with no improving move.

| Branch | How each proposed pair earns reward |
| --- | --- |
| Earlier uniform | Worst-load improvement plus the mean bonus across eight loads |
| Earlier self-play | Same improvement and a bonus selected by a learned tester |
| Best reply | Same improvement and a bonus selected by an exact regularized response to the current designer |
| Improvement alone | Worst-load improvement with no bonus |

The first two controls are already trained. For **Best reply**, find the [eight expected bonuses](load-incentives.md#what-is-the-strongest-reply) under the designer’s current distribution. On every request the tester weights are proportional to the exponential of the negative expected bonus divided by 7.5 in (pN nm)². Take the designer gradient holding that distribution fixed. Because the tester is at its regularized optimum, the resulting derivative is also the derivative of the minimized objective. The tester sees the whole distribution, never a sampled action. No additional model needs to predict its move.

The **improvement alone** control asks whether the entire bonus term is helping. Its adversary could choose the hardest load separately for each proposed edit. This removes the bonus on every action. The best reply above must use the same distribution for all actions on a request. The difference matters when two candidate edits have different worst loads.

## Test the frozen designers

The [protocol](../configs/best-reply.json) was fixed after the training-only diagnosis and before grading the [960 placement requests](load-feedback.md#which-cases-are-new). Use the original prompt for the primary comparison. Compare the final designer against the self-play designer that trained with the learned tester. Give both the same feedback and one physical trial. Compare the reduction in worst squared torque error after fallback. **Positive means Best reply saved more.**

Average paired differences over the three seeds and all cases, weighting every seed and request equally. Also report the change on the prompt that names the two hardest loads, the improvement-only branch, the uniform opponent, supervision and the additive rule. Keep each register and its 15 overlapping bands with the same displacement. Show each direction and both radii, then omit each direction with its two radii in turn. These are eight new offsets for the same family of stationary gears.

Use the prompt each designer saw in training. Commit the weights before generating the test prompts. Compare the raw scores from two passes in opposite order of prompt conditions and reproduce the earlier checkpoint and supervised logits. Commit the decisions for both studies before looking up paired outcomes. No held-out simulator scores go to either training opponent.

## Check the training calculation

Write `P` for the incumbent’s worst cost, `C[a,j]` for the cost of trial `a` at load `j` and `W[a]` for that trial’s worst cost. In (pN nm)², the guaranteed gain is `G[a] = max(0, P − W[a])`. The bonus is `B[a,j] = min(G[a], W[a] − C[a,j]) / 2`. A trial that does nothing earns no bonus. At least one load on each trial has zero bonus.

With designer probabilities `p` and load probabilities `q`, maximize the expected gain and bonus divided by 150, plus `0.05 KL(q ‖ uniform)` and minus `0.025 KL(p ‖ supervised)`. Use the minimizing `q` at each step. The improvement-only control keeps the expected gain and the designer penalty. These are training scores. We compare the actual gain of a single choice after fallback at evaluation time.

Start with both [earlier runs](load-feedback.md), keeping the same checkpoint folder. Under `ROOT` use `pair-trial-prefix` and `load-feedback-prefix` for the frozen input states, `pair-trial-models` and `load-feedback-models` for the parent weights and `pair-trial-labels.i64` for the measured training costs.

```sh
reply_fit() {
    python scripts/workshop/reply_fit.py "$@" --checkpoints "$CHECKPOINTS" \
        --root "$ROOT" --labels "$ROOT/pair-trial-labels.i64"
}
reply_fit fit --mode plain
reply_fit fit --mode informed
reply_fit record
reply_fit verify
```

Each seed and prompt uses the same supervised starting scores for both branches. The [CPU check](../src/nanollm/workshop/reply_audit.py) reads the optimizer traces in training order. It recomputes gain, bonus and both penalties from the integer costs and the recorded logits using [separate code](../src/atompile/best_reply.py). The logit check also covers the beginning and end of training. A successful check establishes agreement on these scores, without claiming bitwise reproduction of gradient updates on other hardware.

## Choose a drawing blind

Complete both [Load Feedback](load-feedback.md) prediction passes and freeze the choices. Put the SHA-256 of `reports/load-feedback-choices.json` in `CONTROLS` and that of `reports/best-reply-fit.json` in `FIT`. Use the previous `ROOT`. Leave both studies ungraded until after recording these decisions.

```sh
reply_moves() {
    python scripts/workshop/reply_players.py "$@" --fit "$FIT" --controls "$CONTROLS" \
        --root "$ROOT" --output "$ROOT/best-reply-play-$PASS"
}
PASS=1
reply_moves --play plain --checkpoints "$CHECKPOINTS"
reply_moves --play informed --checkpoints "$CHECKPOINTS"
PASS=2
reply_moves --play informed --checkpoints "$CHECKPOINTS"
reply_moves --play plain --checkpoints "$CHECKPOINTS"
PASS=1
reply_moves --record --repeat "$ROOT/best-reply-play-2"
reply_moves --verify --repeat "$ROOT/best-reply-play-2"
```

Each pass contains 8,309,760 scores including the base and supervised references. The [decision code](../src/atompile/reply_actions.py) subtracts the checkpoint score at each marker and adds the same physical prior as in training. It checks the reference logits against Load Feedback and the drawing against the physical pair at that index. The [second decoder](../src/nanollm/workshop/reply_players.py) checks the selected action using the training implementation. Publish `reports/best-reply-choices.json` before opening the trials.

## Score the same choice in the same installation

Run both studies in the order above. After sealing the choices and scoring Load Feedback, put the SHA-256 of `reports/best-reply-choices.json` in `CHOICES`, that of `reports/load-feedback-results.json` in `EARLIER` and the path to the signed angle tables in `TABLES`.

```sh
reply_grade() {
    python scripts/workshop/grade_reply.py --choices "$CHOICES" --earlier "$EARLIER" "$@"
}
reply_grade --record --root "$TABLES"
reply_grade --verify --root "$TABLES"
reply_grade --verify
```

The [scorer](../src/atompile/reply_results.py) uses the previous results for any move already measured at that placement. It saves the cost at each of the eight loads, the missed and clipped angle counts and the balance check for each additional move. Both full measurements require the same neighborhood digest for each request as Load Feedback, including unchosen moves. The last command recomputes the comparison using the two published sets of trial records alone with the frozen submissions and single edits.

For each of 2,880 matched decisions, subtract the reference designer’s gain from the challenger’s. Include every zero, even on a request where no move could help. In `primary`, `total_units` divided by `denominator` gives the exact signed average in (pN nm)². `wins` counts positive differences. `request_wins` counts requests with a positive sum over all three seeds. `same` counts identical proposed moves even when both were rejected. Conditional means among different moves, requests with a possible improvement and cases where either designer found one appear separately. An empty subset has a null mean.

## Try a Best Reply designer

Download [the twelve adapters](https://huggingface.co/nicktitterton/nanollm/tree/reply-designers), both blind submissions, optimizer traces and six sets of matched supervised predictions.

```sh
python scripts/download_experiments.py reply-designers
export SHA=7914069010b02396683bb373278bd69b80c17040ffbb19c7a194726d19a968c2
# For the retracing commands below
python scripts/download_experiments.py load-feedback pair-designers feedback-designers
```

Use the repository at the matching revision. The first two examples require only CPU and the evaluation package. See the [installation instructions](training.md) for the model extras.

```sh
python scripts/workshop/try_reply.py --view informed --policy reply
python scripts/workshop/try_reply.py --view plain --policy floor --index 959 --seed 2731505
```

Use `--live` with the full local base on CUDA to rerun the final block. Give `--checkpoints` the parent checkpoint folder. A saved question uses its original batch. With `--live --request file.json`, give exactly the `request` and `feedback` objects from the example. This uses a batch of one and may have different rounding. The output `decision` contains the actual tooth masks, all 432 residual scores with the physical prior added, the proposed word and the incumbent. Both views use a width of 400 at test time. The earlier plain training run used 384.

### Check training and inference separately

Use the same published `load-feedback` tables for both comparisons. To check the optimizer, use `pair-designers` and `feedback-designers` as the parents. Put all four folders under `artifacts/experiments`. Set `SHA` to the SHA-256 of `reply-designers/manifest.json` and `CK` to the checkpoints folder. The export script verifies 12 PEFT adapters, rebuilds 1,024 training records and recovers the 960 test outcomes without another simulation. The last command runs the full language model on the original GPU stack and checks 8,309,760 logits against the saved arrays. No training prefixes are required.

```sh
python scripts/workshop/export_reply.py audit --verify --model-sha256 "$SHA" --checkpoints "$CK"
python scripts/workshop/reply_replay.py --model-sha256 "$SHA" --checkpoints "$CK" \
    --verify reports/reply-designers-replay.json
```

## Did a best reply change the training result?

The [twelve new adapters](../reports/best-reply-fit.json) each ran 384 updates. The Spark checked all 4,608 updates from the stored training traces. For each prompt the average reduction in worst-load squared error was highest against the best reply. On the plain prompt it beat self-play in all three seeds. With the extra cue it did so in two.

| Training prompt | Supervised | Uniform | Learned tester | Improvement alone | Best reply |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 53.333 | 61.547 | 61.616 | 61.416 | 62.006 |
| With the load cue | 49.269 | 60.869 | 61.077 | 61.045 | 61.194 |

All entries use (pN nm)² averaged over 1,024 training requests and three seeds. Rejected edits count as zero. The difference between reinforcement objectives was small beside the improvement over supervision. These figures cover training requests only. The comparison on unfamiliar shaft and phase settings is a separate test.

## Which proposals changed?

The [saved choices](../reports/best-reply-choices.json) cover 960 requests. Each row below compares the same prompt and seed on each request across all three seeds, giving 2,880 decisions. These are counts of **different edits proposed**, before the acceptance test. A request can change its proposal without changing the installed gear.

| Prompt | Reward | Different from self-play | Different from additive |
| --- | --- | ---: | ---: |
| Plain | Best reply | 249 | 2,266 |
| Plain | Improvement alone | 229 | 2,248 |
| Load cue | Best reply | 331 | 2,267 |
| Load cue | Improvement alone | 266 | 2,282 |

The two new objectives disagreed with each other 262 times on the plain prompt and 242 times with the load cue. The Spark repeated all 8,309,760 output logits exactly. No top choice tied across the twelve designers. The [earlier submissions](load-feedback.md#which-choices-changed-before-scoring) and these choices were committed before using any new test scores.

## Did a stronger opponent help on new installations?

A little on average. On the original prompt, the best-reply designer gained **83.500** against **83.037** for self-play with a learned tester. The additional reduction of **0.463 (pN nm)²** was positive for each seed. It changed sign at the larger displacement radius and when direction 3 was left out. Training with a uniformly drawn load gave **84.377**, the best mean of these controls.

The [complete results](../reports/best-reply.json) use the same 960 requests as [Load Feedback](load-feedback.md#did-the-load-cue-improve-the-installed-gear). Each number is the mean reduction in the final gear’s worst squared torque error in (pN nm)². Higher is better. No credit for a rejected trial. The best possible reduction with all costs available was 157.150.

| Method | Plain | With cue |
| --- | ---: | ---: |
| Additive | 79.420 | 79.420 |
| Supervised | 73.148 | 72.312 |
| Uniform opponent | **84.377** | **80.077** |
| Learned tester | 83.037 | 78.208 |
| Improvement alone | 84.070 | 78.018 |
| Best reply | 83.500 | 78.461 |

The same comparison with the cue gave a gain of 0.253 over self-play. That version lost on the middle seed and at the larger radius. Neither best-reply player led its column.

### How sensitive was the result?

Each entry is the best-reply gain minus the learned-tester gain. In the last row, remove both radii of just one direction, keeping every register and load band for the others.

| Group | Plain | With cue |
| --- | --- | --- |
| Three seeds in order | +0.057, +0.979, +0.353 | +0.864, −1.325, +1.222 |
| Half and full radius | +1.289, −0.363 | +0.716, −0.210 |
| Directions 1 through 4 | −0.193, −0.917, +2.440, +0.523 | −0.250, +0.519, −0.591, +1.336 |
| Omit each direction | +0.682, +0.923, −0.196, +0.443 | +0.421, +0.165, +0.535, −0.108 |

The original-prompt designers made the same proposal on 2,631 of 2,880 matched decisions. Of the 249 changes, 53 benefited the deployed gear and 33 hurt it relative to self-play. The other 163 did not change the resulting score. Average the three seeds on each request and there are 46 wins, 27 losses and 887 ties. With the cue there are 39 wins, 55 losses and 866 ties. The gains were large enough to give a small positive mean despite more losses in the latter case.

**Keeping the better gear mattered more than the opponent.** On the plain prompt the best-reply designer improved on the incumbent 1,279 times. Accepting every proposal would have increased the worst cost by 135.500 on average. Checking the new trial and rejecting the other 1,601 was part of the task. All 28 [additional measurements](../reports/best-reply.json.gz) beyond the shared record passed the independent replay. The task concerns stationary torque at eight offsets, with no test of sustained rotation.
