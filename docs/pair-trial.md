# One more simulation. Which pair should get it?

Two single edits can interfere at a shared contact. If only one more simulation fits the budget, which pair of edits should a designer try?

Use the **same mass and envelope** for every proposal in a request. Measure eight signed loads across a complete turn and minimize the worst squared torque error. Keep the lowest cost you can guarantee from the initial measurements. The extra trial can only displace that gear by **strictly** improving the worst cost.

This is a practice task on the [Tooth Combinations](tooth-combinations.md) measurements. Its training examples informed the design. The 480 test requests also appeared in [One Tooth](one-tooth.md). Their individual probes, the original model scores and the underlying contact tables are public. We will freeze all new trial proposals before computing their grades. Reserve new installations for an independent benchmark.

## Where do the 432 choices come from?

Start from the register's draft and measure every single cut change, three per tooth. A drawing costs one query, regardless of the number of angular samples.

| Allowed drawing | Count | What can a designer know after 49 queries? |
| --- | ---: | --- |
| Unchanged draft | 1 | Measured |
| Change one tooth | 48 | Measured |
| Change two teeth at least four steps apart | 648 | Exact from the individual changes |
| Change two teeth one to three steps apart | 432 | Some share contacts. Spend the last query here. |

Count steps around the shorter part of the ring. As in [Distant Teeth](distant-teeth.md#how-could-single-measurements-reveal-a-pair), two distant edits cannot affect the same angle. Add the two single costs and subtract the draft cost **at each signed load**. Apply the balance rule to the finished drawing once. The best of the first 697 becomes the incumbent. Resolve equal worst costs by the smaller sum and then the smaller base-four drawing number.

The 50th query is a full drawing selected from the remaining 432. We precomputed the angle tables to train, check and score the players. The budget counts the information a competing designer receives, not the cost of constructing those tables. We separately calculate every possible outcome for the upper bound.

## How should the designer use its last query?

- **Additive** uses the same sum of single effects on a near pair. This time it is a prediction.
- **Nearest** adjusts the prediction for each load by the error of that calculation on a nearby training installation. Look up the same two physical cuts in the same register. Use [the existing distance rule](../src/atompile/whole_pattern.py) for shaft spacing, axial displacement and starting load.
- **Median** takes the middle error at each load separately across eligible installations. Use the closest load band at each one. Average the two middle values for even counts.

A training diagnostic leaves the whole installation out of both lookup methods. Seven other training installations have its register. At test time use all eight, adjusting for the doubled angular grid. Every method sees the same 49 observations on the current request. The two lookups also need access to prior interaction measurements.

## How much is one extra trial worth in training?

1,002 of the 1,024 incumbents were separated pairs. Across all requests, the mean worst cost of the starting incumbent was 32,089.30 (pN nm)². Only 501 requests admitted any strict improvement in the neighborhood. About 53% of nearby pairs had at least one error in the additive estimate.

| Choice | Better | Worse before fallback | Final cost | Mean gain | Available gain captured |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive | 411 | 613 | 32,032.85 | 56.46 | 73.2% |
| Nearest | 433 | 591 | 32,024.61 | 64.69 | 83.9% |
| Median | 287 | 737 | 32,043.66 | 45.64 | 59.2% |
| Best in hindsight | 501 | 523 | 32,012.22 | 77.08 | 100.0% |

Using the nearest installation gained **8.23** more than adding the measured changes. These are averages over all requests. Keeping the fallback matters. Even the best nearby pair was worse than the incumbent in 523 cases.

The [training check](../reports/pair-trial-training.json) covered 1,156,096 drawings with repeated requests counted separately. We summed the direct signed angular readings and independently used the four-tooth windows. Both traversals agreed on every cost. Of 2,367,684,608 angle and load readings, 20 hit the clipping rule, all on near pairs. No pose was missing and no drawing tripped the balance charge.

## Can GPT-OSS spend the query better?

The [rules](../configs/pair-trial.json) fix three training seeds. Feed GPT-OSS-120B a new prompt with the dimensions, register, loads, draft and alternative cuts in order of their single-edit mean cost. Show the best additive trial starting at each tooth and an approximate gain. The decoder also has every exact additive estimate.

For a start `i`, code `10 + 9d + 3a + b` sets tooth `i` to alternative `a` and tooth `(i + 1 + d) mod 16` to alternative `b`. Each index runs from 0 through 2. One distribution covers the 16 starts and 27 codes. Subtracting the untouched model logits leaves Additive as the initial policy. A second player chooses a challenging load.

After four supervised epochs predicting the best actual trial, compare two forks with six more epochs each. One uses uniform loads. In the other, the tester learns to minimize the improvement. A rejected proposal earns zero. For an accepted proposal with gain `g` in the worst cost, the hardest load pays `g` and an easier load can pay up to `1.5g`. Divide by 150 during training. Compute the exact expectation over all 3,456 pairs of actions.

The primary comparison is **self-play minus Additive** in final worst cost. Pair the differences on each request and average the three seeds before combining requests. A negative value favors the trained policy. Report comparisons with Nearest and Median too. These are rigid stationary measurements. The test cannot establish power delivery, durability or performance after deformation.

## Rebuild the training cases

Use the [contact tables](combination-tables.md) and an empty file path in a scratch directory. Use `--record` first in a fresh experiment. The training file is a headerless array of 1,024 × 432 × 8 little-endian signed 64-bit integers in physical catalog order. The [reader](../src/atompile/pair_trial.py) provides the permutation into prompt order.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
script=scripts/workshop/pair_trial.py
python "$script" --root "$TABLES" --output "$WORK/trials.i64" --verify
```
