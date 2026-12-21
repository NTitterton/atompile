# Seven placements with distinct trajectories

A new request can reuse old physics. Two customers can ask for the same gear pair at different support limits. The simulation is identical up to a change in how we grade it. This matters when we ask whether a policy works on installations we have yet to measure.

The primary [Full Turns](full-turns.md) comparison still gives the designer all 75 moves. This secondary experiment keeps the same 336 reserved requests and offers **seven placements each**. All **9,408** of their long simulations have different settings. None repeats a setting in the six earlier schedules below. We fixed this [menu](../reports/disjoint-menu.json) and [comparison](../configs/disjoint-turns.json) using only requests, decisions and the simulator inputs, before reading the new test grades.

## Try it offline

A fresh installation includes the requests, menus and trained geometry policies. The exported prompts hide the original ordering variable and cohort labels. Supply one of the seven three-character codes for each request ID in a JSON object.

```sh
nanollm turns export --disjoint runs/seven.jsonl
nanollm turns choose --disjoint --policy short-league runs/seven-league.json
nanollm turns choose --disjoint runs/seven-first.json
```

The last command always chooses the first allowed code. Every request has its own menu. A valid code for one can be invalid on the next.

## Did the gain survive removing repeated trajectories?

Yes for **average delivery** on this restricted menu. The [committed choices](../reports/disjoint-choices.json) yielded a [paired change](../reports/disjoint-results.json) of **+1.98 percentage points** from full-turn supervision to league play. The 90% interval was +1.11 to +2.91. Both proposed the same placement on 178 of 336 requests. The league gained ten four-pass requests and lost five. The interval for the change in their fraction ranged from −0.30 to +3.27 percentage points.

| Policy on seven options | Mean delivery | Passed all four / 336 |
| --- | ---: | ---: |
| Uniform expectation | 8.62% | 17.3 |
| Full supervision | 10.93% | 26 |
| Full league | 12.91% | 31 |
| Full direct reward | 13.19% | 34 |
| Geometry supervision | 14.24% | 32 |
| Joint league, five fixed tests | 13.67% | 27 |
| Joint league, five adaptive tests | 13.77% | 28 |
| Best mean with hindsight | 17.03% | 47 |

There were **49** requests with an eligible all-pass choice. Maximizing mean delivery with hindsight passed all four on 47. Joint adaptive search gained 0.10 points of mean delivery relative to fixing its five choices in advance. Its 90% interval of −0.13 to +0.37 includes zero.

```sh
nanollm turns score runs/seven-league.json --disjoint --against runs/seven-first.json
```

This example compares the geometry league trained with short rewards to taking the first legal position. To score another submission, use the [entry reader](full-turns.md#recover-a-committed-entry) and select a name beginning with `seven/`.

## How much physics is familiar?

The 336 requests contain 25,200 possible placements. They refer to 35,046 distinct simulations at 5 fs. Check the identity of all four settings for each placement. The nominal run depends on the requested pitch period. The near, far and reverse trials use a common period, so changing only the nominal period can leave three matches. Two different requests can also lead to the same four settings.

| Earlier schedules checked | Distinct settings in common | Placements with no matches | Three matches | Four matches |
| --- | ---: | ---: | ---: | ---: |
| Initial transfer, revisions, placement panel and 384 cycle requests | 10,210 | 15,556 | 3,864 | 5,780 |
| Also exclude the fixed shortlist and new revision schedules | 16,056 | 10,657 | 4,920 | 9,623 |

Each request retains between 11 and 71 placements after the second exclusion, with a median of 31. Some of those placements still share simulations **within** the reserved panel. The [exposure report](../reports/turn-exposure.json) includes the per-study counts and the identities of its inputs.

## Why seven?

1. Reject any placement that repeats a setting in a previous schedule. Group the rest by the identity of their near trial. Check that every pair sharing any simulation falls into the same group. This leaves 3,691 groups.
2. Give each request one slot per desired option and allow each group to fill a single slot. With eight options the maximum flow fills 2,681 of the 2,688 slots. The [certificate](../reports/disjoint-menu.json) names 39 requests whose combined 305 groups cannot fill 312 slots.
3. Seven options need 2,352 slots. Find a complete matching of minimum total cost using the fixed hash of the request and code. This reproducible tie-breaking procedure uses no physics score. Verify that the 2,352 placements reference 9,408 distinct settings.

Both hosts recovered identical menu bytes. To repeat the calculation with the [Machines snapshot](../README.md#use-the-v1-snapshots) and the committed [v1 moves](../reports/turn-previous.csv.gz), run

```sh
python scripts/turn_exposure.py
python scripts/disjoint_menu.py
```

## What can we conclude?

Use the same trained players and retain their original 75-way probabilities before restricting the eligible moves. For a single proposal compare the full-turn league to supervision. For [five probes](five-probes.md) compare a player that sees the last results before proposing again with a player that chooses all five up front. Both can spend five short tests and then keep one of those positions. Include the uniform expectation and best achievable delivery on the restricted menu.

The metric is mean delivered work over four trials per request, counting failures as zero. Resample whole requests within gear pair, load and period. The intervals describe variation within the same set of gear pairs. All pairs appeared in v1 short trials, some support limits are closely related, and the same rotor models occur repeatedly. This checks exact trajectory reuse. Generalization to unfamiliar tooth profiles or different dynamics needs a separate study.

### Reproduce the submissions

The [selection script](../scripts/disjoint_choices.py) takes the fitted 75-way policies, the six [five-probe ensembles](five-probes.md), the question table, the prompt states and the short readings. It does not load any long test grades. Its `--short-only` mode needs only the supervised and self-play fits on short data plus the original GPT-OSS states. It is a check on model deployment, with two additional controls that can see the short measurements of every position. Both machines recovered all 2,352 choices from these seven policies exactly.

```sh
python scripts/disjoint_choices.py --short-only --dest runs/seven-short.json
```

The full comparison requires the completed training runs. Freeze it first, then use the [separate scoring program](../scripts/disjoint_results.py) after the referee has graded the full test set.

```sh
python scripts/disjoint_choices.py
python scripts/disjoint_results.py
```

The [tests](../tests/test_disjoint_choices.py) replace every unobserved short reading with a nonfinite value to check that it cannot affect any proposal. A synthetic task gives all excluded choices perfect scores. The code must still measure uniform and best achievable delivery using only the seven eligible options.
