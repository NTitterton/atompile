# Do the same designs win when their letters trade places?

Take two mounting options. In one prompt they appear at A and D. In the other, D and A. A model could choose A in both because it likes the letter. Can the underlying scores distinguish the better installation?

The [machine practice set](machine-practice.md) has two orders for six events. Moving the last three choices to the front gives three exact swaps per question. Compare A with D, B with E and C with F. Each original prompt still shows all six options. This diagnostic reuses the [GPT-OSS scores](../reports/practice-predictions.json.gz) and [Inkling scores](../reports/inkling-practice.json). It gives a reader both presentations. The main practice score continues to allow only one answer per prompt.

## Which preferences survived the move?

Count a match when **the same listed option** has a strictly higher score in both orders. Include every pair, even those with a “none” option or identical physical outcomes. A tie in either presentation earns no match. Each event has 48 questions, each with three comparisons. A fitted row pools the same questions across three seeds.

| Player | Pairs per event | Output | Light | Diameter | Mount | Repair | Exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS base | 144 | 79 | 101 | 111 | 6 | 0 | 0 |
| Inkling base | 144 | 80 | 75 | 95 | 0 | 38 | 14 |
| Shims supervised | 432 | 205 | 246 | 359 | 147 | 75 | 45 |
| Shims uniform opponent | 432 | 176 | 204 | 310 | 98 | 46 | 51 |
| Shims self-play | 432 | 232 | 215 | 272 | 133 | 41 | 33 |
| Rebuild supervised | 432 | 165 | 240 | 308 | 97 | 25 | 25 |
| Rebuild uniform opponent | 432 | 156 | 240 | 303 | 73 | 42 | 21 |
| Rebuild self-play | 432 | 156 | 237 | 320 | 96 | 30 | 52 |
| Sectors supervised | 432 | 122 | 192 | 264 | 31 | 81 | 191 |
| Sectors uniform opponent | 432 | 156 | 216 | 297 | 85 | 25 | 126 |
| Sectors self-play | 432 | 154 | 218 | 306 | 74 | 28 | 120 |

Unmodified GPT-OSS reversed every preference in **both** Repair and Exchange. No GPT-OSS comparison tied. On Exchange, the supervised Sectors players agreed in 44.2% of pairs. Self-play reduced that to 27.8%. On Diameter those same methods agreed in 61.1% and 70.8%. Stability alone cannot tell us which option works.

For a different question, [how often did the highest of all six options stay the same?](machine-practice.md#did-gpt-oss-follow-the-same-option) A single winner can survive while the relative order of two weaker options reverses.

## Cancel a fixed preference for a letter

Suppose the same gear appears first at A and then at D. Compare its scores with the rival that trades places with it. Use the model's scores before converting to probabilities.

| Presentation | Gear | Rival | Difference |
| --- | ---: | ---: | ---: |
| Original | 7 at A | 3 at D | +4 |
| Rotated | 4 at D | 6 at A | −2 |
| Sum | 11 | 9 | +2 |

This illustration gives a combined preference for the first gear. A fixed boost to A adds the same amount to each total. A constant shared by all letters in a prompt also cancels. A preference that changes with the wording or neighboring rows can remain. Each pair saw its own two positions. This procedure cannot determine whether A is better than B after removing arbitrary letter preferences.

The [preference file](../reports/practice-pairs.json) contains one string for each player, event and view. Read three consecutive characters per question in numerical ID order. `+` favors the first member of the original pair, `-` favors the second and `=` indicates a tie. The rotated view already accounts for the swap. The combined view uses the sign of the sum of the two differences, preserving their magnitudes. Voting on signs alone would give no preference in every reversal.

## Which comparisons have a physical answer?

* For Output, Light and Diameter compare **two actual machines**. Omit pairs containing “none”. One qualified design beats an unqualified one. When both qualify, prefer higher guaranteed torque, lower moving mass or smaller swept diameter, respectively. Record equal primary values and two ineligible proposals separately.
* For Mount, Repair and Exchange, use the number of passing starts or sectors. Score the machine installed after the repair screen, including cases where the draft stays. Distinguish a perfect pass against a partial result from a comparison of two imperfect outcomes. Set aside equal counts.
* Exclude Forecast because the status labels have one order.

For each remaining pair, give a model one point for the stronger machine, half for a tied model score and zero for the weaker one. Average over pairs and seeds **within a question** first, then give each informative question the same weight. A random choice earns 50% in expectation. Show both presentation scores and the difference between the combined result and their average. Split the comparison by task and by which side of the original pair won. Related questions and seeds share designs. Do not treat these comparisons as independent trials.

## Reproduce the preferences

The [reader](../src/atompile/practice_pairs.py) uses standard Python, checks all four model receipts and requires neither weights nor an answer key for this step. From the checkout root run

```sh
python scripts/workshop/practice_pairs.py choices --verify
```

The verified SHA-256 is `f308d5112f33cfd530a5cf38b65b97d15f24ce5589f2bb56a63692aaf70a8337`. The [physical scoring code](../src/atompile/practice_pairs.py) was fixed before grading. Recreate the comparison with the published practice answer receipt.

```sh
python scripts/workshop/practice_pairs.py grade --verify \
    --preferences f308d5112f33cfd530a5cf38b65b97d15f24ce5589f2bb56a63692aaf70a8337 \
    --answers a5371e7d49a79830d275bc3765c29b6f577439f5efc165457bce9efc8b73eceb
```

## Which machines did the models prefer?

Pooling both orders helped Inkling on Light. Its preference for the better gear reached **74.4%**, up 10 percentage points on the average of the two single presentations. On Exchange the Sectors self-play designers led the combined comparison at 57.1%, down 1.3 points from their own single-presentation average. A simple correction for a preferred letter did not consistently improve decisions.

Each column reports the fraction of credit after pooling the two sets of scores, with equal weight per informative question. A coin flip earns 50% in expectation. The informative question counts are 16, 45, 42, 42, 25 and 46 in column order. The [pair records](../reports/practice-pairs-scores.json) also show each order separately and which side of the pair held the better machine.

| Player | Output | Light | Diameter | Mount | Repair | Exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS base | 46.9% | 61.1% | 47.6% | 47.6% | 48.7% | 36.2% |
| Inkling base | 53.1% | 74.4% | 61.9% | 39.3% | 50.7% | 44.7% |
| Shims supervised | 46.9% | 61.1% | 47.6% | 48.1% | 43.1% | 32.7% |
| Shims uniform opponent | 46.9% | 61.1% | 47.6% | 45.9% | 48.2% | 34.8% |
| Shims self-play | 46.9% | 61.9% | 47.6% | 51.1% | 41.1% | 34.5% |
| Rebuild supervised | 46.9% | 62.2% | 46.8% | 47.2% | 50.2% | 37.8% |
| Rebuild uniform opponent | 46.9% | 62.6% | 47.6% | 48.8% | 50.4% | 38.9% |
| Rebuild self-play | 46.9% | 62.6% | 47.6% | 47.2% | 49.6% | 36.2% |
| Sectors supervised | 46.9% | 60.4% | 47.6% | 45.9% | 58.0% | 51.9% |
| Sectors uniform opponent | 45.8% | 61.5% | 47.6% | 49.9% | 54.9% | 57.0% |
| Sectors self-play | 46.9% | 61.9% | 47.6% | 47.5% | 52.9% | 57.1% |

The filter keeps 395 physically informative comparisons per player across 216 questions. Multiple comparisons can come from the same list. One strong preference does not ensure that the best of all six options was chosen. These combined results cost two presentations and stay separate from the [single-prompt scores](machine-practice.md#what-did-the-models-get-right).
