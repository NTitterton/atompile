---
base_model: openai/gpt-oss-120b
library_name: peft
language:
- en
datasets:
- nicktitterton/atompile
tags:
- lora
- reinforcement-learning
- materials-science
- safetensors
---
# nanoLLM · Rate carbon exchanges

Twenty-four GPT-OSS-120B adapters score individual material exchanges through a carbon gear, or try to find a weak sector on the same drawing. A pair of designers and testers uses six independent requests for each decision. The two formats differ by two counts that summarize the other five choices.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/edit-ranking.md) · [Games and exact drawings](https://huggingface.co/datasets/nicktitterton/atompile/tree/edit-ranking) · [Examples](example.json) · [Full results](results.json)

## What changed?

On 335 new menus, the original self-play players averaged 0.503, individual ratings averaged 0.561 and individual ratings with counts averaged 0.602. Choosing the highest estimated net gain scored 0.758. The main gain varied by training seed and reversed in the largest search history. The new testers picked sector 1 in every game. Equal questions in different batches sometimes received different scores. Keep each canonical batch of six together. These scores describe a spring network at fixed composition. They give no evidence of a working drive or a lighter gear.

The [menus](https://github.com/NTitterton/atompile/blob/dd3e8409b341b2664569c853b43aeb84c7ab0832/reports/ranking-menus.json), [two fits](https://github.com/NTitterton/atompile/blob/039432ef34110e57b02fbc156967b31ef2d48ee7/reports/ranking-fit.json) and [decisions](https://github.com/NTitterton/atompile/blob/a62a052e681631ba2fda2bc58167fba02bd3d0c7/reports/ranking-choices.json) were public before test measurements began. These are related H16 gears in a linear spring approximation. The tasks measure selection among legal moves, with no demonstration of working under load in a moving machine. All answers are now public practice.

## Choose a player

The plain model reads a description of the parent and a single candidate edit. The ranked model also sees the number of other offers with higher estimated gain and higher estimated net gain. See the [prompts](https://github.com/NTitterton/atompile/blob/main/src/atompile/edit_ranking.py) and [adapter folders](architecture.json).

| Folder | Role |
| --- | --- |
| Root | Self-play designer, first seed 2731503 |
| `supervised` | Designer trained on best actions for a uniform tester, same seed |
| `direct` | Supervised designer after reward optimization with the uniform tester, same seed |
| `tester` | Adversary trained alongside the first self-play designer |
| `2731504/` or `2731505/` | Corresponding four roles, including `league` for the self-play designer |

For the ranked prompt, prepend `ranked/` to every path above. The two root roles are fixed by seed order. The original [Sectors adapters](https://huggingface.co/nicktitterton/nanollm/tree/sector-players) remain separate.

Sort the six numerical feature tuples lexicographically and read each separately. Load one adapter at a time and use the final nonpadding position. Designers subtract the B logit from the A logit in float32. Take the first maximum, then recover the original physical index. Testers average each digit logit over six requests in float64, round to float32 and subtract the unmodified model's corresponding mean in float32 before taking the first maximum. The tester's input excludes the designer decision.

## Training

We used 996 drawings and the complete six by eight payoffs. For each seed the designer trained for four passes over menus where the choice mattered. Supervision gives equal probability to tied winners. From this same starting point one branch optimizes expected score against a fixed uniform opponent. The other updates both players simultaneously using the exact expected reward and separate regularization terms. Both branches use six passes over the complete training set. The adversary is held fixed when differentiating the designer and vice versa. [Rules](settings.json) · [Optimizer](shims.json) · [Training](training.json) · [Predictions](choices.json)

Each adapter has **331,776 learned values**. Rank-16 LoRA affects the query, key, value and output projections of block 36. The MXFP4 base and vocabulary stay frozen. The first 35 blocks see six separately padded 208-token inputs in each batch. The last block trains on up to 16 menus of six. The evaluation uses one menu of six at a time. Hardware or precision differences may affect scores. See the [replay guide](https://github.com/NTitterton/atompile/blob/main/docs/edit-ranking.md#what-will-a-model-release-contain) for the exact configuration.

The underlying geometries derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Retain the source notices in the [data release](https://huggingface.co/datasets/nicktitterton/atompile/tree/edit-ranking/provenance).
