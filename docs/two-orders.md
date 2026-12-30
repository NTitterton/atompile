# Does reading both orders help?

On [Open Exchange](open-exchange.md#does-the-order-of-choices-matter) the same self-play designer chose a different physical trade in **1,139 out of 1,320** comparisons after reversing the list. Scoring those choices will tell us how much this mattered. Here we ask a narrower deployment question. If we can pay for two requests, should we combine the scores?

This is a follow-up prompted by the **observed choices**, with its decision rule and predictions fixed while the evaluation solves were running. The original single-request score remains the principal test. All players have seen the same families and each gear has a fixed legal inventory. No player sees the response of a modified gear before choosing.

## Decide without a preferred end of the list

1. Present the chain list in each direction. Keep the existing GPT-OSS logits for every chain. Map both sets of indices back to the physical endpoints before scoring legal pairs.
2. For each pair, add its removal and fill scores within each view. Average those two totals. Choose the maximum, breaking ties by the order of the **physical** pairs. Run this for every designer and seed separately. Do not mix the outputs of different seeds.
3. Swap the two sets of already aligned scores. Require the same decision. Record how often this rule keeps the first choice, keeps the reversed choice or selects an entirely different physical trade. Separately count agreements and changes to just one endpoint.

The resulting rule treats the two presentations equally. It guarantees agreement under a complete reversal of that list. It makes no guarantee under an arbitrary reordering. Scores for a causal query can depend on the preceding chains as well as their positions.

## How to judge the extra request

Compare the combined choice to selecting a single presentation by fair coin. Compute the exact average of the two **outcomes** for that comparator, never the better of the two. The primary quantity is the difference in bounded weakest-sector score for self-play on the original load axes. Average paired differences over the three seeds within each drawing and then over drawings. Report both search families, their history seeds and the shifted loads. Keep all unresolved outcomes at −1 and use the same 0.2% threshold on every sector for a pass. Show the base model, supervised designers and uniform-opponent designers as controls.

Also report the comparison on the subset where the combined method chooses a third trade. This is a description of what changed. The three choices can share endpoints, and the subsets differ across policies. The combined choices reuse the complete legal-pair response table. They receive no special additional solves or influence over the original experiment's direct checks.

## Verify the decision rule

From a source checkout with the [training dependencies](../AGENTS.md#checks), use the published scores and inputs. No checkpoint or GPU is required. Substitute `--record` for `--verify` for a fresh output path. The first command makes no use of the new physical measurements.

```sh
job=scripts/workshop/two_orders.py
python "$job" choose --verify
python "$job" grade --verify \
    --choices "$(sha256sum reports/two-orders-choices.json | cut -d' ' -f1)" \
    --report "$(sha256sum reports/open-exchange.json | cut -d' ' -f1)"
```

## When did combining scores change the proposal?

The [frozen choices](../reports/two-orders-choices.json) include every physical option index and comparison. The first column counts cases where the original and reversed lists agreed. The next three split disagreements by the trade chosen after averaging scores. A third choice is legal in both lists and won in neither individual presentation.

| Designer | Both agreed | Kept original | Kept reversed | Third choice |
| --- | ---: | ---: | ---: | ---: |
| Base | 1 | 98 | 92 | 249 |
| Supervised | 140 | 364 | 339 | 477 |
| Uniform opponent | 177 | 394 | 341 | 408 |
| Self-play | 181 | 378 | 362 | 399 |

All 4,400 combined decisions had a unique maximum. The base model chose a third trade 56.6% of the time. Self-play did so on 30.2% of the 1,320 requests pooled over its three training seeds. The repeated computations matched before grading.

## Was the second request worthwhile?

**No for the self-play designer.** The [paired comparison](../reports/two-orders.json) shows a drop of 0.00482 in mean weakest-sector score compared with randomly presenting one of the two orders. Averaging over the seeds first, 207 gears gained, nine tied and 224 lost. The change was −0.00517 for the fixed history and −0.00440 for the updated history. Two training seeds lost ground and one gained 0.00056.

| Player | One order | Combined | Score change | Passed on one | Passed when combined | Score change, shifted loads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS | −0.18999 | −0.22585 | −0.03586 | 8.98% | 7.50% | −0.03746 |
| Supervised | −0.09892 | −0.12668 | −0.02776 | 15.27% | 11.74% | −0.02863 |
| Uniform opponent | −0.14306 | −0.15091 | −0.00785 | 4.51% | 3.03% | −0.00805 |
| Self-play | −0.14305 | −0.14787 | −0.00482 | 4.77% | 3.71% | −0.00536 |

The pass columns require improvement of at least 0.2% on all eight original axes. The combined self-play rule managed 49 passes in 1,320 attempts. A single random presentation would have yielded 63 in expectation. Among the 399 cases where combining scores chose a third option, 211 improved and 188 got worse. The losses outweighed the gains, with a mean change of −0.00996 on those cases. The result motivates a [different way to read a list](single-chains.md), with one context for each distinct physical description.
