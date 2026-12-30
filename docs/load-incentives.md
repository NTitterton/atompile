# What can a better tester change?

In the [one-trial game](pair-trial.md), the designer chooses one pair of edits. The tester chooses a signed load without seeing the move. Both keep the unmodified incumbent as a fallback. A tester cannot take away the improvement a gear earns on its worst load. It can only reduce the **extra** reward a designer earns if the tester names an easier load.

All six testers in [Load Feedback](load-feedback.md#did-the-new-prompt-change-training) named load 7 on every training case. A tester can learn something about its input without changing the most likely load. Conversely, an opponent that changes with the input might reward worse guesses more often.

## What is the strongest reply?

Hold one of the final self-play designers fixed. Use its full distribution over 432 actions, including the physical prior. Score each trial on all eight loads. For a particular trial let `g` be its improvement in worst-load squared error after fallback. At load `k` the extra reward in (pN nm)² is

```text
bonus[k] = 0.5 × min(g, largest trial cost − trial cost[k])
```

Rejected trials contribute zero. For each question, average these eight values over the designer's distribution. Call the resulting vector `b`. The tester wants to minimize `q · b + 7.5 KL(q || uniform)`, where `q` is its distribution over loads. The weight 7.5 comes from undoing the payoff divisor of 150 in the training objective with a penalty of 0.05. Lower is better.

The [best response](../src/atompile/load_incentives.py) assigns probabilities proportional to `exp(−b / 7.5)`. To see why, call that distribution `p` and substitute its log probabilities. The difference between the objective at `q` and the objective at `p` is exactly `7.5 KL(q || p)`. We check that identity numerically on each question. The single best **constant** distribution follows the same formula with `b` averaged over all questions.

## Does the response fit the question?

Keep the trial probabilities and change only the tester distribution. Average over all assignments from a different question. Also make a tighter comparison, assigning only between different displacements with the same rotational register and signed load band. The average penalty for deviation from uniform stays the same. The difference in expected bonus measures whether pairing a tester with the right measurements helps.

A positive gain over the constant strategy means the learned distribution does better. A positive gain over a swap means the matching measurements help. The two gains can have different signs. Report hard decisions separately, including load 7, the incumbent’s worst load and the best single load for the whole split. Count ties as hits. A question with zero bonus for every load provides no incentive to distinguish loads.

The two optima use simulator answers in hindsight, so neither is a deployable control. The diagnostic freezes the designer. It cannot predict how that designer would have changed under a different training opponent. Run the same tests on the [960 new cases](load-feedback.md#which-cases-are-new) and all four prompt and weight combinations only after the original grading is complete.

## Did anything change when the top choice stayed the same?

Yes. The [1,024 training games](../reports/pair-trial-training.json) included **523** where no available edit could beat the incumbent, even in hindsight. All eight bonuses are zero in those cases, so the penalty alone favors a uniform tester. In every run, the exact bonus was sensitive to the tester on all 501 other requests.

For a single fixed load, 7 was best against each designer. On the 501 sensitive cases it hit the minimum bonus 351 times for the original prompts. The incumbent’s hardest load hit it **415** times. With the extra cue, load 7 hit 354, 357 and 361 times. The incumbent rule hit **418**, **419** and **415** times. The second competitor in each case reads the incumbent’s eight costs. Both choose before the trial.

The table compares **probability distributions** under the training objective, averaged over all 1,024 requests and three seeds. It omits the part of the designer’s score that stays the same under every reply. The objective includes the deviation from uniform and uses (pN nm)². Lower is better. Each column holds the corresponding designers fixed.

| Tester | Original prompt | Extra load cue |
| --- | ---: | ---: |
| Uniform | 24.54 | 24.11 |
| Best constant distribution | 18.34 | 18.19 |
| Learned distribution | **17.00** | **16.63** |
| Best response to each question | 5.28 | 5.32 |

All six trained distributions improved on the best constant. Swapping distributions between displacements at a fixed register and load band raised the objective by 0.74 in the original runs and 0.54 with the cue. Both comparisons show that the distribution carries useful information about the mounting. With the cue the mean probability assigned to load 7 was 62.5%. The optimal response averaged only 29.8%.

This leaves two different research questions. Can a tester use the available evidence as effectively as the incumbent rule when forced to choose a single load? And would learning against a better distribution improve the gear? These [training results](../reports/load-incentives-training.json) measure neither a gain in mechanical performance nor generalization. The two columns use different trained designers, so comparing their best-response values does not isolate the effect of changing the tester.

## Did the tester’s advantage carry over?

**It reversed.** On all twelve combinations of training prompt, evaluation prompt and seed, the learned distribution did worse than the best single distribution fit to the 960 new requests. It still beat uniform play. Both optima below have access to the evaluation costs in hindsight. This table measures room for improvement against a fixed designer.

| Training | Prompt used now | Uniform | Best constant | Learned | Best per question |
| --- | --- | ---: | ---: | ---: | ---: |
| Plain | Plain | 33.35 | 21.60 | 24.00 | 6.95 |
| Plain | Cue | 30.50 | 20.29 | 22.68 | 6.65 |
| Cue | Plain | 28.59 | 20.08 | 22.43 | 6.70 |
| Cue | Cue | 32.48 | 21.28 | 22.84 | 6.87 |

Average over three seeds within each row. Units are (pN nm)². Lower is better. On matched plain prompts the learned tester cost **2.39** more than the best constant. With the cue in both places the difference was **1.56**. Reassigning each tester's distribution to another displacement at the same register and load band helped by 0.137 and 0.056 respectively on average. Those averages cover only eight displacements. Two of the twelve individual runs favored keeping the original assignment.

On 349 of 960 requests, every trial has zero bonus. Keep these in the table above. For the other 611, count how often a single reply minimizes the expected bonus over the designer's 432 possible trials.

| Matched prompts | Learned top choice, always 7 | Incumbent's hardest load |
| --- | ---: | ---: |
| Plain | 417, 415, 415 | 515, 513, 513 |
| Cue | 421, 420, 426 | 511, 518, 516 |

The [measurements](../reports/load-incentives-test.json) average over each designer's probabilities before finding the strongest reply. [Load Feedback](load-feedback.md#did-the-tester-find-the-worst-load) instead asks which load is worst on an individual proposed gear. Those counts answer different questions. [Training a designer against an exact response](best-reply.md#did-a-stronger-opponent-help-on-new-installations) yielded only a small gain over the learned tester and still trailed uniform training.

## Replay on CPU

Use the [public Pair Trial data](pair-tables.md#propose-a-change), both sets of saved model scores and a checkout with NumPy, PyArrow and safetensors. The analysis reads only the training split from Pair Trial. Supply the original training folders or the two exported adapter folders. For a new output use `--record` once on a fresh path.

```sh
job=scripts/workshop/load_incentives.py
root=artifacts/experiments
python "$job" training --data "$root/pair-trial" --plain "$root/pair-designers" \
  --informed "$root/feedback-designers" --verify
```

The test mode reads its answer matrices from the completed [Load Feedback archive](feedback-tables.md). It needs the checked-out dataset receipt and results. Both run on CPU with saved model scores.

```sh
python "$job" test --data "$root/load-feedback" --verify
```

[Best Reply](best-reply.md) trains new designers under the exact response and under improvement alone. It keeps the same supervised starting weights and the same held-out placements as Load Feedback.

## Can we choose the probabilities from training alone?

The best constant above has the advantage of knowing the answers. Try two simple rules that use **only the original 1,024 training games** to set their probabilities. This is a retrospective check. We have already seen the earlier results on both panels.

* **One distribution.** Fit one regularized best response to the average training bonus.
* **Incumbent table.** Group training questions by the hardest load on the incumbent. Fit a regularized response to the mean bonus in each group. If a load never occurs as hardest during training, use the first rule. For ties take the lowest index.

Give each final designer its own table. On each new request read just the incumbent’s hardest load, reconstructed from the original 49 measurements. This rule sees the index even for the plain designer. It can use more information than the plain text tester. Keep each designer with the prompt it trained on. Compute the regularized objective on all 960 requests, including those with no improving trial. Lower is better.

Our primary comparison is **the table against the learned tester when both have the cue**. Show the difference on each seed and after removing each displacement direction at both radii. Include uniform play, the single distribution and the plain runs as checks. This test keeps designers fixed. It cannot say how a designer would learn against one of these rules.

### Reproduce the training-only testers

The incumbent’s hardest load was 6 on 196 training requests and 7 on 828. Thus the [fitted table](../reports/tester-transfer-fit.json) has just two data-dependent rows. On the training requests with the cue, its objective averaged 15.88. The learned tester scored 16.63 and the best constant scored 18.19.

Use the same installations of Pair Trial and the trained adapters as [above](#replay-on-cpu). Repeating the fit requires no new test data. The test stage derives its choices from the observations before reading the trial outcomes.

```sh
root=artifacts/experiments
job=scripts/workshop/tester_transfer.py
python "$job" fit --data "$root/pair-trial" --plain "$root/pair-designers" \
  --informed "$root/feedback-designers" --verify
python "$job" test --data "$root/load-feedback" \
  --fit 59cccfa1c86dd5f1081699deb9a04e3c8dd979c0ff2b7cf8feae957017f649b1 --verify
```

### Which tester transferred?

**The two-row table won on average.** On the same 960 new requests, the hardest load on the incumbent was 6 in 274 cases and 7 in 686. All six tables favored the incumbent's hardest load for those two groups. No fallback was needed. Even the single distribution fitted on training data beat the learned tester on every seed.

| Designer | Uniform | Learned tester | One distribution | Incumbent table |
| --- | ---: | ---: | ---: | ---: |
| With the cue | 32.48 | 22.84 | 22.11 | **20.31** |
| Plain | 33.35 | 24.00 | 22.50 | **20.44** |

Values are the [regularized objective](../reports/tester-transfer.json) in (pN nm)². Lower is better. For the main comparison, the extra designer bonus fell from 16.98 to 11.59. The penalty rose from 5.86 to 8.73. The net benefit was **2.526**, or 11.1% of the learned tester's objective. This percentage concerns the tester payoff. It gives no estimate of an improvement in the gear.

| Sensitivity check for the cue | Learned cost minus table cost |
| --- | --- |
| Three training seeds | +3.002, +2.411, +2.164 |
| Each displacement direction | −1.536, +6.344, +1.138, +4.156 |
| Omit one direction and its two radii | +3.879, +1.253, +2.988, +1.982 |

The advantage survived every omission and reversed in the first direction alone. The table beat the learned tester on just 412, 448 and 387 of 960 requests. Its gains on fewer requests outweighed more frequent losses. This result suggests using the known incumbent load as a baseline in future self-play experiments.
