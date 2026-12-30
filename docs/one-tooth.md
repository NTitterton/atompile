# Which single tooth would you change?

The [ranked GPT-OSS designers](tooth-combinations.md#did-the-designer-learn-a-combination-or-a-shortcut) learned a useful shortcut. Pick the cut with the lowest individual cost at every position. All nine trained designers gave that same answer throughout training. If two cuts interfere with each other, which one should we undo?

**Start from the drawing that shortcut makes.** Keep it, or change one of its sixteen teeth to one of three other cuts. The 49 possible answers have the same mass and size. Aim for the lowest squared torque error on the worst of eight signed loads. A larger mean error can be the price of handling one difficult load better.

## What does the designer know?

There are two sets of 49 drawings. Only the first is visible before a decision.

| Drawings | Center | Available information |
| --- | --- | --- |
| Probes | The original register-specific draft | Measured costs at all eight loads, including each one-tooth change around the draft |
| Answers | The combination of individual winners | The combined gear and 48 possible changes to it. The designer gets no new measurement. |

If the two centers happen to coincide, the designer already has all the answers. Some cases have just a few shared drawings. Report overlap in the held-out test. Keep all 480 requests and use the same two angular grids and four displacement pairs as [Tooth Combinations](tooth-combinations.md#what-is-held-out). These two experiments share their test conditions.

## How much can one repair improve?

On the **training** requests, the best single repair lowered worst-load cost on 1,018 of 1,024 gears. The mean improvement was 326.11 (pN nm)², about 1% of the original cost. That is the limit of what one change could do on these examples. The additive estimate found about half of it.

| Decision | Worst-load cost | Mean cost | Better than keeping | Worse | Best possible answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keep the independent choices | 32,292.80 | 29,737.63 | 0 | 0 | 6 |
| Add the individual effects | 32,130.32 | 29,990.75 | 883 | 138 | 627 |
| Best in hindsight | 31,966.69 | 29,843.21 | 1,018 | 0 | 1,024 |

To get the additive estimate, start with each of the eight original draft costs. For each altered site add its measured change from the draft. Charge any imbalance penalty once. Choose the candidate with the smallest maximum estimated cost over the eight loads. This takes one step, while the [earlier greedy rule](tooth-combinations.md#how-much-do-combinations-matter) can take sixteen.

Both traversals on the Spark checked [all 50,176 drawings](../reports/one-tooth-training.json) by two methods. Add up the four-tooth window scores. Separately read the signed error at every angle using just the positions that can affect that angle. All 102,760,448 readings were valid and within the clipping threshold. None of the training candidates tripped the imbalance penalty. The [full cost table](../reports/one-tooth-training.json.gz) contains integer sums over 256 positions in squared thousandths of a pN nm. Divide by 256,000,000 to recover the entries in (pN nm)².

## Can a model improve on adding the individual effects?

Use the [same frozen ranked prompts](../reports/combination-tokens.json) and 120B model in two new runs. The observer sees the same summaries. Both decoders start from the independent gear. They give every complete repair a score by comparing the proposed digit with rank zero at the edited position. Subtract the scores of the unmodified model in the same batch before comparing the digits. The unedited drawing has residual zero. One softmax covers **all 49 answers**.

- **Plain** starts with equal scores. Ties favor keeping the gear, then the lowest tooth number and then the lower rank.
- **Guided** adds the unrounded physical estimate from all 49 probes. Give the smallest predicted worst cost a score of zero. Subtract one point per additional 150 (pN nm)², stopping at −8. Before any updates, this decoder makes exactly the additive choice.

Teach the best single repair for four epochs. Continue for six epochs against uniform loads or against another learning player that selects a signed load. Half the loss depends on the worst load on the selected drawing, half on the tester’s choice. Average over all 392 pairs of actions at each update. The [training code](../src/nanollm/workshop/one_tooth_fit.py) keeps all three seeds and the [CPU check](../src/nanollm/workshop/one_tooth_audit.py) recomputes every objective from the scores.

The [primary comparison](../configs/one-tooth.json) is guided self-play against the additive estimate, pairing choices on worst-load cost. Also check how often a revision helps or hurts, compare the plain and supervised models, and try copying the action number at the nearest training request. This is a stationary torque exercise. A result here leaves motion, contact under deformation and delivered work open.

## Reproduce the training checks

Use the [Whole Pattern training tables](whole-pattern.md), the ranked prefix directory from [Tooth Combinations](tooth-combinations.md#can-the-two-encodings-use-the-same-training-run) and the same pinned weights and numerical libraries. The label check only needs the tables and the published files. Use `--record` before verification to create reports in a fresh experiment.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmd=scripts/workshop/one_tooth_fit.py
python "$cmd" labels --root runs/whole-pattern --verify
pin=5053a1ef58de20f5d8711db263f44ecea958932fd844f61357eda3329acd90c7
for mode in plain guided
do
  set -- "$mode" --training "$pin" --checkpoints "$CHECKPOINTS" \
    --output "runs/one-tooth-$mode"
  python "$cmd" "$@" --cache runs/combination-prefix-ranked --fit
  python "$cmd" "$@" --verify
done
```
