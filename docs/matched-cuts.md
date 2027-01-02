# Can the designer tell which wheel needs which cuts?

A designer can score well by favoring two reliable cuts. It may also learn that the best answer depends on where the two teeth sit. [Two Cuts](brake-players.md) gives us a way to ask a harder question. When the two missing positions stay fixed and the other 14 cuts change, does assigning the model’s answer to the right wheel improve the score?

This is a **secondary comparison**. [The main test](brake-players.md#what-would-self-play-add) compares self-play with supervision on 480 random drawings. The [additional protocol](../configs/matched-cuts.json) uses those same responses and simulations. We fixed it after drawing the questions and before training these players or measuring the test wheels.

## Keep the sites fixed

Pick any two of the 16 positions. Exactly four test questions are missing those two teeth. Call them A, B, C and D. Suppose the designer answered 00, 11, 11 and 30 in that order.

* On A, compare the score of 00 with the average score of **11, 11 and 30**, all on A. Keep both copies of 11.
* On B, compare 11 with the average of **00, 11 and 30** on B. One alternative is identical to the chosen answer. That contributes a tie.
* Repeat for C and D. Do this for each of the 120 possible pairs of missing positions.

A wheel’s score is its credit on 128 starts, averaged with failures included. Each credited start has to work at all five brakes. A successful choice in this comparison earns more on the particular target than the same player’s other answers do. It can still lose to a simpler rule overall.

Subtract the average credit with the other three responses from the credit with the player’s own response. Average this difference over **all 480 drafts**. The main number here uses the GPT-OSS self-play designer’s ensemble. An answer that depends only on the two site numbers must get zero. A player that changes its mind often can get a negative result.

### Two checks on the calculation

Within each group of four, there are nine ways to move every response to a different question while using all four exactly once. Averaging their scores must give the same result as the three-alternative calculation. We verify that equality on integers before converting to score units.

To see typical variation, assign the four original responses at random within each group, including assignments where a question retains its own response. All 24 orders have the same probability. Make 20,000 complete assignments on the same 480 questions. The mean of these random scores can differ from the three-alternative mean because some responses stay in place. The exact mean over all 24 orders puts one quarter of its weight on the correct assignment and three quarters on the alternatives.

The middle 95% of those shuffled scores describes the sensitivity to reassigning existing actions. It cannot establish performance on another set of gears. The 1,440 individual comparisons reuse drawings and answers.

## What else gets checked?

* Compare all 17 designer submissions on credit and number of starts that worked at all five loads. Report the number of site pairs on which the designer ever varied its answer.
* For each of the 12 inspectors, **hold the self-play designer’s answer on the target fixed**. Change which opening the inspector challenges. Measure how much better the best possible edit would do there than the actual designer’s choice. Larger differences mean the inspector located more costly mistakes.
* Check the constant answers and the rule that depends only on the two missing positions. All three must score exactly zero change, even if they score well in absolute terms.
* Leave out the repeating wheel. It has only one question at each pair of sites.

## Check your own submission

The [comparison script](../examples/benchmark/matched_cuts.py) takes the same 480 designer responses as [Two Cuts](../examples/benchmark/README.md#two-cuts), optionally with one opening from your inspector on each drawing. Use only the random `test` split. It checks the original [test archive](../reports/brake-test.json) and its published digest before grading.

```sh
PYTHONPATH=src python examples/benchmark/matched_cuts.py designs.jsonl --inspector checks.jsonl
```

* `design` reports mean credit. `starts` measures robust starts per wheel out of 128. `inspection` measures the regret exposed by the supplied checks against the supplied designs. For the original comparison all inspectors face the same self-play designer.
* `own` scores each answer on its intended drawing. `other` averages its three alternatives. `difference` gives the signed gap in the same units.
* `varied_pairs` counts the groups with at least two distinct choices. `higher`, `lower` and `equal` compare the assignment totals on 120 groups. `wins`, `losses` and `ties` count the 1,440 individual comparisons.
* `shuffled` gives the random reference for the designer, including fixed points. We record the exact expectation and the counts relative to the original score. The interval uses the 500th and 19,500th smallest sums among 20,000 draws.

The script runs with standard Python. A [second implementation](../scripts/workshop/matched_cuts.py) checks the individual scores, links them to the primary result and sums the random assignments by column in both orders. In the synthetic test, a constant player gives exactly zero difference. A player given the correct one of four disjoint good actions earns 105 more robust starts per wheel than its three alternatives. These checks use invented payoffs for testing only.

## How much did the right drawing help?

The self-play designer scored **0.339223 on its own drawings and 0.337808 with the other three responses**. The gain of 0.001414 corresponds to 0.201 additional robust starts per wheel and changes in the work credit. The designer varied its answer on 118 site pairs. Its own assignment scored higher on 67 pairs, lower on 51 and the same on two.

| Policy | Varied pairs out of 120 | Own | Other three | Difference | Change in robust starts per wheel |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen GPT-OSS | 118 | 0.336025 | 0.334727 | +0.001298 | +0.183 |
| Supervised | 120 | 0.337561 | 0.337399 | +0.000162 | +0.031 |
| Fixed opponent | 117 | 0.339211 | 0.337652 | +0.001560 | +0.220 |
| Self-play | 118 | 0.339223 | 0.337808 | +0.001414 | +0.201 |
| Local triples | 118 | 0.341050 | 0.337791 | +0.003258 | +0.462 |
| Pair of positions | 0 | 0.339066 | 0.339066 | 0 | 0 |
| Always 00 | 0 | 0.339049 | 0.339049 | 0 | 0 |

The local rule and self-play earned nearly identical scores with the other three responses. On the intended drawing, the local rule led by 0.001827. Its advantage here came from assigning cuts to particular wheels. Both policies varied their answers equally often by the site-pair count. Supervision varied on every pair and gained the least among these five adaptive choices.

In **19,165 of 20,000** random assignments the self-play responses scored worse than in the actual assignment. The other 835 scored better. The actual score is inside the middle 95% range of 0.336948 to 0.339351. This check allows a response to stay on its original drawing. The reference mean of 0.338162 includes those matches.

The self-play inspector exposed 0.145181 avoidable loss on the intended drawings against its own designer and 0.137865 after exchanging openings. The gain was 0.007317. The fixed inspector gained 0.009137 and supervision gained 0.003463 against the same self-play designs.

A second calculation checked all 88,320 entries in the [pairwise tables](../reports/matched-cuts.json.gz) and the shuffled sums in the [full results](../reports/matched-cuts.json). These are the same 20 fs launches used in the [original test](brake-players.md#did-the-players-improve-on-new-wheels).

[Outer Pairs](outer-pairs.md) proposes a direct test of the neighborhood information in the prompt. It uses a fresh set of drawings and depends on the [numerical check](fine-cuts.md) of the original advantage.
