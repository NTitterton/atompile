# What torque would you promise?

Four carbon gear pairs weigh **121,998.151 Da each**. You get one bid for each. Pick a torque from the table or abstain. A gear earns its bid only if it passes all eight directions at that level. One failed direction costs the whole bid.

| Allowed torque in pN nm | Credit if all eight pass | Credit otherwise |
| --- | ---: | ---: |
| 1,000 · 1,040 · 1,045 · 1,050 · 1,055 · 1,060 · 1,065 | The bid | 0 |
| 0 (abstain) | 0 | 0 |

We average over the four gears, including abstentions. The [registered comparison](../configs/torque-bids.json) subtracts the mean credit of logistic regression from that of the three self-play models acting together. A higher score wins. We also count exact best bids, failed bids and abstentions, sum the torque left on the table, and score probability estimates over all 224 tests.

## What does a pass mean?

Use the original resting shapes of Loss, Original, Shared and Spring from [Tested Torque](tested-torque.md#four-drawings-and-one-extra-starting-shape). For each direction start again, fix the hub, load to 535 pN nm, increase to the chosen level and release. Both load steps must settle without damage. At the second step the twist in the load direction must be between 20 and 40 millidegrees, endpoints included. On release the gear must return to its initial shape within the [specified tolerances](tested-torque.md#what-counts). An unresolved trial fails.

A bid is a claim about **one tested level**. A pass at 1,050 would earn full credit even after a failure at 1,045. The best bid is the highest passing level or zero if none passes. We test every level, independent of the bids.

## What have the players seen?

The [Eight Signs](eight-signs.md) training set includes the four drawings tested at 1,070 pN nm in a single step. The seven new final torques use a second load step. These four nominations tell us about changing the load on familiar shapes with a different loading history. They cannot establish a success rate on unfamiliar machines. The new starting shape called Shifted stays out of this test.

For each of the seven loads, scale the original spring estimates by torque divided by 1,070. Use the stored estimates before conversion to integer millionths of a degree. Each GPT-OSS-120B prompt contains one torque, the mass and the eight estimates in one of four orders. At 1,070 the extension reproduced all 16 original token sequences, answer positions and the logistic inputs. The [question record](../reports/torque-bids-questions.json) fixes the new 112 contexts, including checks of the next digit after every marker.

Reuse the 18 GPT-OSS-120B adapters from the earlier game with no further training. Each model outputs probabilities for eight separate tests. Put the signs back in physical order, average the probabilities over the four presentations, then average over the three seeds within each stage. Round to 11 decimal places. Choose the highest level at which **all eight probabilities reach 0.5**, or abstain. This is a fixed decision rule. The signs share one physical drawing, so the product of those probabilities would be a poor estimate of joint success.

The inspector can point to a difficult sign. Its choice does not affect the bid. We report its expected squared error against the ensemble forecast alongside the error obtained by choosing uniformly.

The other contestants include frozen GPT-OSS, the training pass frequency, two simple spring rules, constant bids and a player with extra measurements. That last player scales the actual earlier twists at 1,070, disqualifying a sign if its earlier load was unresolved or it failed to recover. The forecaster only reads spring estimates at prediction time.

## What the players promised

**The primary comparison is already a tie.** Self-play and logistic regression [submitted identical bids](../reports/torque-bids-choices.json) on all four drawings before the new force measurements. Whatever passes, the difference in their mean credit must be zero. Their probabilities differed on all 224 separate tests. Keep the forecast evaluation and the physical measurements separate from the bidding result.

| Player or rule | Loss | Original | Shared | Spring |
| --- | ---: | ---: | ---: | ---: |
| Self-play · fixed opponent · supervised | 1,000 | 0 | 1,000 | 1,000 |
| Logistic regression · either spring rule | 1,000 | 0 | 1,000 | 1,000 |
| Frozen GPT-OSS-120B | 0 | 0 | 0 | 0 |
| Training pass frequency | 1,065 | 1,065 | 1,065 | 1,065 |
| With earlier 1,070 measurements | 1,050 | 0 | 1,060 | 1,050 |

Bids are in pN nm. Zero is an abstention. All nine individual trained forecasters agreed on the bids. For example, on Spring at 1,040 pN nm the lowest probability from self-play was 0.452, compared with 0.389 from logistic regression. Both fall short of the 0.5 bidding threshold. At 1,000 the corresponding values were 0.801 and 0.724.

The two GPT-OSS traversals agreed on all 34,048 scores. We replayed all 26 direct and 18 probability submissions in the checkout, the released wheel and the standalone AtomBench archive. A contestant with the earlier measured response has extra information and is listed separately.

## Who earned the most torque?

**Self-play tied logistic regression at 750 pN nm per drawing.** Both bought the same safety margin. Each promised 1,000 on three drawings and abstained on Original. Those three bids cleared all eight tests. Both players left 160 pN nm across the four drawings, or 40 per drawing, below the best available total.

| Bidder | Mean credit in pN nm | Failed bids | Abstentions | Mean squared error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Self-play | 750 | 0 | 1 | 0.15077 |
| Fixed opponent | 750 | 0 | 1 | 0.14751 |
| Supervised | 750 | 0 | 1 | 0.18914 |
| Logistic regression | 750 | 0 | 1 | **0.13050** |
| Original GPT-OSS | 0 | 0 | 4 | 0.35027 |
| Training pass frequency | 0 | 4 | 0 | 0.14972 |
| Always bid 1,050 | 787.5 | 1 | 0 | No forecast |
| Earlier measurements available | 790 | 0 | 1 | 0 |

The best constant in hindsight earned nearly the maximum despite a failed bid on Original. A failed bid costs its credit but incurs no additional penalty. Risk and mean credit tell different stories here.

**The strongest clue was a previous measurement.** Scaling the earlier 1,070 twists in proportion to torque and checking the earlier recovery flags predicted all 224 binary outcomes, including the 33 failures. It earned the maximum possible mean of 790. That player had already seen an actual response on each sign of each wheel. The four drawings are familiar and the range of new loads is narrow. The test says little about forecasting an unseen gear.

Of the learned forecasts, logistic regression had the smallest squared error. The self-play inspector selected signs on which its partner had expected squared error 0.17990, up from 0.15077 for a uniformly selected sign. The inspector tests where the forecasts are weak and cannot change the submitted bids.

The [complete scores](../reports/torque-bids.json) include every seed. We independently reconstructed the 26 bid sets and 18 sets of probabilities from the [saved predictions](../reports/torque-bids-choices.json) and [force grades](../reports/tested-torque.json). The checkout, 1.0 wheel and standalone archive all gave the same result using the current exercise.

## Try it with AtomBench

The [exercise](../examples/benchmark/torque_bids.py) works in a checkout with Python 3.11 or later. The released wheel and standalone AtomBench archive can also supply the imports. Give each competitor the exported questions alone.

```sh
export PYTHONPATH=src
game=examples/benchmark/torque_bids.py
python "$game" show direct 0
python "$game" export direct runs/bids
python "$game" export forecast runs/probabilities
```

Keep the two tracks separate. In **direct**, a question shows seven rows of estimates for one drawing. Supply four lines like the first example. In **forecast**, ask each question independently and submit 28 lines like the second example. The scorer converts forecasts to bids with the rule above. The archived models use four presentations internally. The exercise accepts the resulting estimate in the displayed sign order.

```json
{"id":"direct-00","torque_pN_nm":1040}
```

```json
{"id":"forecast-00","probabilities":[0.92,0.85,0.93,0.81,0.57,0.47,0.42,0.59]}
```

Use one JSON object per line, with the exact fields shown. Missing, repeated or invalid responses earn zero for that drawing, even when abstention would have been correct. The forecast track charges the maximum squared error on each missing or invalid sign panel. Unknown IDs and unreadable lines are counted separately. Keep files within 4 MiB, 4,096 lines and 4,096 bytes per response.

Use the following commands to score your file or replay a submitted player. The replays of direct bids repackage existing decisions so the two scorers can be compared. They do not represent a second round of model queries.

```sh
python "$game" score direct my-bids.jsonl
python "$game" score forecast my-probabilities.jsonl
python "$game" replay forecast league
python "$game" verify
```

## Reproduce the forecasts

Use the [original model environment](eight-signs.md) and point `MODELS` at the directory of Eight Signs adapters. The [runner](../scripts/workshop/torque_bids.py) uses the [frozen players](../src/nanollm/workshop/torque_bids.py). Pass `questions` without `--plan` in a copy without the question record to create it. The command below checks the record already in the tree.

```sh
job=scripts/workshop/torque_bids.py
plan=243f7c3841a67a26a23a559be0e7aac1e06ac22ce18ffb84d3f9c332ed4158e1
python "$job" confirm --plan "$plan" --checkpoints "$CHECKPOINTS"
for mode in predict repeat
do
    python "$job" "$mode" --plan "$plan" --checkpoints "$CHECKPOINTS" \
        --models "$MODELS" --output runs/torque
done
python "$job" record --plan "$plan" --output runs/torque
python "$job" verify --plan "$plan" --output runs/torque
```

The second process reverses group and player order. Both runs must yield identical frozen prefix bytes and all 34,048 float32 scores. Use `record` only when there is no published prediction file. The [CPU reader](../src/atompile/torque_bids.py) reconstructs the decisions from the saved scores. The [saved bids](../reports/torque-bids-choices.json) precede every new trial. For atomic states, attempted increments and a CPU replay, see [Torque Levels](tested-torque.md#compare-the-torque-levels).
