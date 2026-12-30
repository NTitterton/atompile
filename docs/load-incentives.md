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

## Replay on CPU

Use the [public Pair Trial data](pair-tables.md#propose-a-change), both sets of saved model scores and a checkout with NumPy, PyArrow and safetensors. The analysis reads only the training split from Pair Trial. Supply the original training folders or the two exported adapter folders. For a new output use `--record` once on a fresh path.

```sh
job=scripts/workshop/load_incentives.py
root=artifacts/experiments
python "$job" training --data "$root/pair-trial" --plain "$root/pair-designers" \
  --informed "$root/feedback-designers" --verify
```

The later `test` mode requires the completed Load Feedback results and dataset audit. It reads its own answer matrices from the new dataset. No additional language model run is needed.

[Best Reply](best-reply.md) trains new designers under the exact response and under improvement alone. It keeps the same supervised starting weights and the same held-out placements as Load Feedback.
