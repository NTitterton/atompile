# How much freedom should the designer get?

An estimate from the existing gear already tells us where carbon might help. In [Single Chains](single-chains.md#did-an-independent-context-fix-the-choice), letting GPT-OSS change that estimate freely made the proposals worse on new moves. Can a designer trained to make **limited corrections** improve a gear of an unfamiliar shape?

This study uses three new families of interiors. All start with the same hub and teeth. Locations, openings and allowed moves vary. The model must move between two and ten carbon atoms from one part of the gear to another while preserving total mass and composition. The goal is to increase stiffness in the weakest of eight sectors. This is a screening test. It gives no direct evidence on running a motor or surviving repeated loads.

## What changes in training?

The [comparison](../configs/bounded-chains.json) reuses the 996 training drawings, 541,980 legal moves, GPT-OSS-120B checkpoint, three seeds and update schedule from Single Chains. For each possible cut or fill, read the score for A minus B before and after applying the adapter. Call its change `d`. The original guided designer adds `d` to its physical prior. The new one adds `0.25 × tanh(d / 4)` instead.

Each move adds two endpoint scores. The learned term can move the difference between two complete exchanges by at most one unit. This allows the model to reorder near ties but preserves a clear preference in the initial rule. The opposing tester can still shift its probabilities freely. Keep supervision, the uniform opponent and the learned opponent separate. Start all reinforcement runs from their corresponding supervised checkpoint.

| Decision | Training | Deployment |
| --- | --- | --- |
| Physical prior | None | Start from the rounded physical estimates |
| Unrestricted | Earlier adapters | Allow their full changes |
| Limited afterward | Same earlier adapters | Apply the limit to the saved score changes |
| Limited throughout | Train with the limit | Apply the same limit |

## What changes in the test?

* **Spiral** openings turn with distance from the hub.
* **Vault** openings shift and tilt through the thickness of the gear.
* **Fork** openings can split into branches near the outer edge.

Each family contributes 32 drawings from a fresh sequence of seeds, with 20 exchanges per drawing. Exclude both directions of every swap that was possible on the training gears, earlier test gears or two [compact transfer](trim-exchange.md) gears. Keep the mass of each candidate distinct from all those training and test mass values. Mass is conserved in one exchange, so the same physical child cannot recur across those groups.

For each drawing, mix ten moves favored by a whole-rim physical estimate with ten further moves selected by a deterministic hash. Every method sees all twenty in the same order. Recompute all responses after each edit, including the sixteen directions across the two grids. A passing move improves each stiffness on the chosen grid by 0.2% or more. Keep every failure in the comparison.

The main question uses the model trained throughout with the limit and an adapting opponent. Give each chain a separate full context. Average the three rewards for each drawing and compare against its fixed prior alone. Report every drawing, even when none of its twenty moves would work. Also test the same decisions with all loads rotated by 22.5°, and compare both ways to compute the input context. The controls separate the effect of applying a limit from the effect of training with it.

## An early stop on an unstable drawing

The [first attempt](../configs/bounded-chains.json) stopped after all 64 spiral candidates, in the first eight vaulted ones. The assembly passed connectivity and chemistry checks but the spring solver detected an unrestrained mode in a starting wheel. It could not assign a reliable physical estimate. No child load case or model nomination had run.

The [second protocol](../configs/bounded-chains-2.json) keeps the same 192 candidate wheels, seeds, order and swaps. It adds one eligibility condition. The starting wheel must admit both the whole-rim and sector calculations under the original numerical tolerances. Record every refusal, keep the first 32 eligible drawings per family and stop if there are too few. A child that fails still counts. This comparison only represents wheels with a well-defined baseline.

## Some estimates exceeded the input limit

The second attempt stopped in the group `vault.008` through `vault.015`. An endpoint estimate exceeded the old reader's limit of one billion ppm. Checking the whole-rim estimate on each starting drawing found nine vaults with at least one potential value over that limit. These are optimistic estimates with the parent displacement held fixed. A very large value may indicate a weak starting structure or an unreliable estimate. It does not establish an improvement in any sector.

The [encoding amendment](../configs/bounded-chains-3.json) keeps all candidates and the original eligibility test. It accepts larger integers while retaining the exact unbinned values for selection and the net estimate control. The prior and GPT receive the original logarithmic bins, which saturate at 999. Zero out the estimates on the separate copy passed to the force solver. As before, the solver requires only geometry. Record which selected menus would have exceeded the old input limit before reading scores.

## How to read the score

The simulator returns a gain in parts per million for each sector. Take the smallest on the selected grid. A gain of 2,000 means the weakest change is a 0.2% improvement. For a resolved move with weakest gain `g`, the reward is `g / (2,000 + |g|)`. The reward is therefore 0.5 at the target, zero for no gain and negative for a regression. A failed solve earns −1. The controls include choosing uniformly from all 20 moves and the best move available with the answers revealed.

For each wheel, subtract the prior's reward from each of the three self-play rewards. Take the mean of those differences, then average over the 96 wheels. Use exact fractions to decide whether a wheel improved, tied or regressed. Record pass rates by individual choice as well, keeping three votes per wheel for the methods trained from three seeds. A single vote from a fixed rule contributes once per wheel. Its comparison with a learned method reuses that same vote for each seed.

The [grader](../src/atompile/bounded_results.py) also separates the three families, the menus with very large endpoint estimates and the cases where no offered move could pass. A rotation changes the sectors used to evaluate an edit, while the proposal stays fixed.

## Which gears reached the test?

Both independent passes produced the same [inventory](../reports/new-wheels.json) and [geometry ledger](../reports/new-wheels.json.gz). A candidate needs a usable starting calculation and 20 legal swaps. Keep the first 32 eligible candidates per family, in seed order. None of the new pair masses occur among the 1,242 excluded values.

| Interior | Seeds tried | Screened | Eligible | In test | Selected pair mass range, Da |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spiral | 387 | 64 | 64 | 32 | 113,859.636 – 125,943.066 |
| Vault | 879 | 64 | 57 | 32 | 115,909.655 – 129,195.776 |
| Fork | 526 | 64 | 64 | 32 | 114,117.089 – 127,540.614 |

Among the vaulted wheels, three starting systems had an unrestrained mode. Four other wheels lacked a complete menu. Seven swaps appear twice within the 96 test menus, each time on different parents. This gives 1,913 distinct swaps and 1,920 distinct edited gears. The comparison treats a wheel as the unit of analysis.

Six vault menus contain a total of ten endpoint estimates beyond the old reader limit. Four encodings saturate. The largest raw estimate is 13,704,122,550 ppm. The [grader](../src/atompile/bounded_results.py) reports those six menus separately and keeps them in the main comparison.

### Rebuild the inventory

From the repository root, use the same [starting data](single-chains.md) and environment as the earlier chain benchmark. The two calculations submit candidates in opposite order. The check step validates the recorded selections without recomputing the elasticity of every parent.

```sh
script=scripts/workshop/new_wheels.py
python "$script" verify --workers 4
python "$script" check
```

Use `record` before `verify` only in a checkout without either output file. The test uses inventory SHA-256 `07f16e06f2e30ffacf20df61e6e5e914eaffe4078131636c19918975f4983580`.

## How much of each prompt is new?

The 96 test wheels use 2,611 chain descriptions, of which 2,508 are distinct. The [token audit](../reports/bounded-inputs.json) found 424 unique descriptions in common with training, accounting for 499 instances. An independent comparison with the earlier test gives 52 descriptions and 59 instances. The same encoding can occur at different physical sites. Matching inputs measure familiarity with a description, even when the complete swaps and the host gears are new.

Each independent context has 127 shared tokens and a nine-token ending. This makes 341,088 tokens for one full pass, compared with 22,699 when the shared portion runs once. The comparison keeps the two calculations separate.

To verify the dictionary, point `CHECKPOINTS` to the same GPT-OSS-120B directory used for [Single Chains](single-chains.md). As with the inventory, create any missing report with `record` before verifying.

```sh
PLAN=07f16e06f2e30ffacf20df61e6e5e914eaffe4078131636c19918975f4983580
python scripts/workshop/bounded_inputs.py verify --plan "$PLAN" --checkpoints "$CHECKPOINTS"
```

## What did the designers learn on the original wheels?

The [training run](../reports/bounded-fit.json) used the frozen GPT-OSS-120B prompt states from Single Chains on the Spark. Each new adapter has 331,776 trainable parameters. Each seed ran four epochs of supervision, then two independent continuations of six epochs from that same supervised adapter. The entire optimizer run took 46.5 minutes. This excludes the earlier computation of the shared prefix and the upcoming inference on new wheels.

| Seed | Supervised passes | Uniform opponent | Learned opponent | Mean largest opponent probability |
| --- | ---: | ---: | ---: | ---: |
| 2731503 | 680 | 670 | 669 | 14.61% |
| 2731504 | 663 | 686 | 684 | 15.16% |
| 2731505 | 692 | 690 | 688 | 16.41% |

The prior alone passed 660 of 996 training drawings. The learned opponents placed the highest probability on the second sector for **every training drawing**. Their distributions still assigned substantial mass to the other seven sectors. For each seed the resulting designer passed one or two fewer training cases than the corresponding uniform-opponent designer. A better fit to the training examples says little about the new interiors.

The independent audit reconstructed 1,008 updates per seed. Its largest absolute discrepancy in the checked means was below 2 × 10⁻¹⁵. No individual correction exceeded 0.25. To check a saved run use the original chain data and frozen feature directory. `MODELS` holds the twelve new adapters, their training traces and the frozen logits.

```sh
python scripts/workshop/bounded_fit.py verify --root "$EXCHANGE" --output "$MODELS" --checkpoints "$CHECKPOINTS"
```

## Try the bounded designer

A desktop CPU can recover individual proposals from the small public decision files in this repository. Use [the reader installation](data.md#install-just-the-reader). Neither this replay nor the physical prior needs a simulation engine, the training corpus or model weights.

```sh
python scripts/workshop/try_bounded.py --index 0
python scripts/workshop/try_bounded.py --index 0 --player prior
python scripts/workshop/try_bounded.py --index 0 --player bounded-direct-2731505 --way shared
```

Indices 0–95 refer to eligible drawings in test order. The ID in the output preserves the candidate number within each family. `remove` and `fill` use original carbon site IDs. The `scores` array is in chain order. A move sums a pair of these entries. Equal scores retain the earliest pair. Only the self-play designer has a corresponding `tester`.

Download the [12 adapters and score dictionary](https://huggingface.co/nicktitterton/nanollm/tree/bounded-players). The CPU lookup only needs Bounded Players. For the training and evaluation replay also fetch the original Open Exchange tables and the guided controls.

```sh
python scripts/download_experiments.py bounded-players
export MODEL=33c331d38c7204455dfdb9337eadd09e14124f0774b694b4deb19ef708a20c88
# To replay the training and evaluation audit
python scripts/download_experiments.py open-exchange chain-players
```

The score table can also handle new combinations of the same codes. For an unknown code use live inference. An inventory is one JSON object in the [original exchange format](exchange-tables.md#play-on-cpu), with site IDs, chain descriptions, legal pairs and the screen record. Model inference assumes the menu has already been checked for legal moves.

```sh
python scripts/workshop/try_bounded.py --index 0 --cached
# In the Spark CUDA environment, with access to the pinned checkpoint
python scripts/workshop/try_bounded.py --inventory gear.json --gpu --checkpoints "$CHECKPOINTS"
```

An individual live call can have different batch boundaries. For a bit-for-bit check of every recorded vote, use `scripts/workshop/replay_bounded.py` with the matching Chain Players and Bounded Players downloads, CUDA environment, checkpoint and replay receipt. The script reads the guided controls from Chain Players. The individual bounded designer does not need the guided weights.

## Which proposals changed?

The two GPU paths both repeated exactly. The [public choices](../reports/bounded-choices.json) and [score arrays](../reports/bounded-scores.json.gz) freeze 471,504 readouts over 2,508 unique descriptions. The two paths can still disagree with each other. The independent contexts are the primary comparison.

| Self-play designer | Changes of proposal when reusing the shared prefix, out of 288 |
| --- | ---: |
| Unrestricted | 90 |
| Limited after training | 18 |
| Limited throughout | 18 |

The three seeds answer the **same 96 questions**. With independent contexts each newly trained self-play designer changed the fixed prior’s proposal on 25 drawings. Relative to the unbinned estimate the counts were 48, 42 and 43. The original ballot note mislabeled the unbinned estimate as the prior. The [frozen proposals](../reports/bounded-choices.json) preserve both controls. A more stable choice need not be a better choice. Compare the rewards per drawing before interpreting the changes.

To check the saved proposals without the GPU, run this command from a checkout.

```sh
python scripts/workshop/bounded_players.py check --picks 9c417da4c8bf57cd775dbf428d38244b51ccf01f710df80234769a696eee9cdb
```

## Did limited corrections beat the physical prior?

**No.** On 96 new wheels the [mean change in weakest-sector score](../reports/bounded-chains.json) was **−0.00239**. Take the mean of the three seeds on each wheel. The designer improved 14, tied on 61 and lost on 21. The seed differences were −0.01044, −0.00703 and +0.01031. A small negative average in this sample leaves considerable uncertainty about another set of geometries.

[Every edit](../reports/new-loads.json.gz) faced the same 16 sector directions. The Spark independently repeated all 1,920 rebuilds and measurements. One edited gear had an unrestrained mode. It earns −1. On the primary eight directions, 243 edits passed, but **36 wheels had no passing option**. The best listed move still improved the weakest sector by some amount on 93 wheels.

| Choice | Mean score | Passes on original grid | Passes after rotating the grid |
| --- | ---: | ---: | ---: |
| Unmodified GPT-OSS | −0.10787 | 14 / 96 | 13 / 96 |
| Unbinned estimate | 0.09481 | 39 / 96 | 38 / 96 |
| Fixed prior | 0.27180 | 44 / 96 | 41 / 96 |
| Self-play, unrestricted | 0.15753 | 111 / 288 | 111 / 288 |
| Self-play, limited afterward | 0.27308 | 132 / 288 | 123 / 288 |
| Supervision with limit | 0.24570 | 130 / 288 | 122 / 288 |
| Uniform opponent with limit | 0.27148 | 132 / 288 | 124 / 288 |
| Self-play with limit | 0.26941 | 131 / 288 | 123 / 288 |
| Best offered for each grid | 0.55461 | 60 / 96 | 60 / 96 |

Each trained row contains three answers on the same wheel. Scores in the second column use the original grid and independent contexts. For the worst rounded change `g` in parts per million, the score is `g / (2000 + abs(g))`. A pass requires `g ≥ 2000`. The final row uses the measurements and gives the upper bound for this menu.

Changing from unrestricted self-play to training with the limit gained 36 passes and lost 16. Applying the limit **after** training scored 0.00366 higher than training with it. Changing the opponent from uniform to learned altered only six choices out of 288, gaining no passes and losing one. Against the prior the main player gained six passes and lost seven. Its score difference became +0.00325 on the rotated grid and −0.01904 on the original grid with the shared prefix. None of those comparisons justifies replacing the physical rule.

### How much depends on a single drawing?

| Family | Improved | Tied | Worse | Mean change |
| --- | ---: | ---: | ---: | ---: |
| Spiral | 4 | 20 | 8 | −0.06140 |
| Vault | 8 | 17 | 7 | +0.01804 |
| Fork | 2 | 24 | 6 | +0.03620 |

The positive fork average came largely from `fork.018`. The [per-wheel difference](../reports/bounded-chains.json.gz) there was +1.34227. Leaving it out gives −0.00593 for the other 31. Omitting the biggest improvement in the vaults, `vault.024`, also reverses the sign of that family average. These are retrospective checks. The reported scores keep all 96 wheels. They measure linear spring responses only.

### Check the numbers

The [load receipt](../reports/new-loads.json) covers the geometry, signs and response files. Verification reads the recorded responses and decisions without rebuilding either model. To repeat the force calculations, run `record` and `repeat` with the same fresh root and plan, omitting `--picks`, then run `verify` with the picks.

```sh
plan=07f16e06f2e30ffacf20df61e6e5e914eaffe4078131636c19918975f4983580
picks=9c417da4c8bf57cd775dbf428d38244b51ccf01f710df80234769a696eee9cdb
loads=fd6b209a78753583dbd587935935d642842a4c59f8d9396653aad00b93eb5d87
python scripts/workshop/new_loads.py check --root . --plan "$plan" --picks "$picks"
python scripts/workshop/grade_bounded.py verify --picks "$picks" --loads "$loads"
```
