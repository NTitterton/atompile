# What if GPT-OSS sees just one chain at a time?

The [Open Exchange](open-exchange.md) designer has a difficult choice. Which of many surface chains should come off a hydrocarbon gear, and where should the same number of carbon atoms go? A different place in the list gave the same chain a different history of earlier tokens. In [two orders](two-orders.md#when-did-combining-scores-change-the-proposal), the self-play players kept the same move on just 181 of 1,320 decisions.

Give each chain a separate context with **one fixed instruction and one marker**. Reuse that computation everywhere the same marker occurs. This makes the comparison independent of order by construction. It also hides which other options are available, which may hurt the choice. Two different sites can even look the same to the model. The legal-pair table still uses their actual identities.

We specified the [comparison](../configs/single-chains.json) after seeing the earlier nominations and the counts below. The spring tests on these 440 evaluation drawings had begun. We will publish the new choices before grading any designer on the new exchanges. This is a follow-up on familiar parents, including repeated exchanges on related drawings.

## Which information is available?

| Split | Gear drawings | Listed chains | Distinct descriptions | Legal transfers |
| --- | ---: | ---: | ---: | ---: |
| Train | 996 | 83,386 | 36,803 | 541,980 |
| Test | 440 | 38,349 | 4,109 | 114,207 |

Keep the [original rounded fields](../src/atompile/exchange_prompt.py). For example, `-000275474032?` means remove a two-carbon chain, at the zero angular bin, radius 27.5 Å and z = −2.6 Å. The final code 032 represents a rough whole-rim loss of one part per million. The plus sign would indicate a possible fill. The decoder permits only exchanges between chains of equal length that already passed the geometry checks.

The model sees each marker after the same 127 tokens. Read the logits for A and B immediately after the marker. Then ask which of eight directions is weak. Read the eight digit logits for the tester. The causal mask prevents that later question from affecting the earlier answer. Clear the marker context before presenting another chain. Use a separate sorted dictionary in each split, so repeated training cases cannot alter the test dictionary.

## Two starting policies

Subtract the unmodified GPT-OSS logit difference from each designer’s A minus B. In the **isolated** run this is the whole score. At initialization every legal pair has equal probability. The **guided** run adds a fixed score derived from the final three digits. If those digits are `b`, the magnitude in parts per million is `2**(b/32) - 1`. Divide by 2,000, the target improvement, and take the inverse hyperbolic sine. Use a minus sign for removing material and a plus for restoring it. Compare this prior alone with the model that learns to correct it.

Sum the two endpoint scores of every legal transfer. Use a softmax in training and the maximum in evaluation, choosing the first physical transfer on an exact tie. The tester averages the change in its eight logits over the actual listed chains, counting repeated markers with their original multiplicity. It receives no grade or sector displacement as input.

Use the same three seeds, GPT-OSS-120B starting weights and rank-16 adapters in the final layer’s four attention projections. First learn which choices most improve the weakest sector. From the same supervised weights make two independent runs with a uniformly sampled sector in expectation or a second GPT-OSS player learning to find a bad sector. Compute the full expectation over all legal pairs and sectors. Keep the [reward, update counts and controls](open-exchange.md) fixed.

## What would count as a gain?

The main comparison is **guided self-play against the fixed prior alone**. For a gain `x` in parts per million in the weakest sector, score `x / (2000 + abs(x))`. An unresolved force solve earns −1. Compare the three seeds on each drawing first. A pass requires at least 0.2% improvement in each of the eight directions.

Report results on the shifted sector centers too. Compare the isolated run, both supervised starts, both uniform opponents, the earlier self-play method and the engineering estimates. Check scores after reversing the list and after presenting odd indices before even indices. Identical choices across presentations only establish consistent formatting. A high spring score still requires [a separate flexible test](flexible-exchange.md).
