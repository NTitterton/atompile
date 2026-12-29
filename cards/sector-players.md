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
# nanoLLM · Move carbon through a gear

Twelve GPT-OSS-120B adapters choose equal-mass edits to one H16 gear or look for a weak spot after an edit. A designer can move two to ten carbon sites from one path to another. An opposing tester tries to find one sector that will fail to improve by 0.2%. The players receive the same numerical description and act simultaneously.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/sectors.md) · [Games and exact drawings](https://huggingface.co/datasets/nicktitterton/atompile/tree/sectors) · [Example](example.json) · [Full results](results.json)

## What changed?

On 440 evaluation menus, the mean score was 0.33622 for the base model, 0.46955 after supervision, 0.48622 with a uniform opponent and 0.48636 in self-play. Ridge regression on the same numerical observations scored 0.77884. It picked an edit that passed all eight sectors on 306 of 440 menus (69.5%). Self-play did so 528 times out of 1,320 (40.0%) across the three seeds. Moving the last three options to the front and reassigning letters left only 206 of those 1,320 physical choices unchanged. These are scores for a carbon spring model on related H16 drawings. They do not measure a physical torque capacity.

The [menus](https://github.com/NTitterton/atompile/blob/9c6b553b2d70d72b759ff4b4f54858f38242ed24/reports/sector-menus.json), [fitted adapter hashes](https://github.com/NTitterton/atompile/blob/0469632a06b27c12fabbf4fbe975f607be8d9c97/reports/sector-fit.json) and [decisions](https://github.com/NTitterton/atompile/blob/45eb300feea9e1c93c490083502765fea8dc92d3/reports/sector-choices.json) were public before test measurements began. The test collection is now public practice. It shares the source lattice and many sites with training. The edits are precomputed legal choices. The results do not establish a physically usable material, a working transmission or unrestricted geometry generation.

## Ask the right player

Use the [exact template and ID order](architecture.json) for a single choice. Take the final prompt position. Compare only A through F for the designer. For a tester, subtract the unmodified model's eight digit logits in float32 from the adapter's eight digit logits, then choose the largest. Ties go to the first code. Under the relabelled ordering, convert a letter through the permutation in `architecture.json` to recover the correct carbon sites. Digits always map directly to physical sectors.

| Folder | Role |
| --- | --- |
| Root | Self-play designer, first seed 2731503 |
| `supervised` | Designer trained on best actions for a uniform tester, same seed |
| `direct` | Supervised designer after reward optimization with the uniform tester, same seed |
| `tester` | Adversary trained alongside the first self-play designer |
| `2731504/` or `2731505/` | Corresponding four roles, including `league` for the self-play designer |

Use one adapter at a time. The root role follows the seed order fixed in advance. See [the replay instructions](https://github.com/NTitterton/atompile/blob/main/docs/sectors.md#what-goes-in-a-checkpoint) for the original inference stack. Downloading the dataset alone is enough to compare all the saved decisions on CPU.

## Training

We used 996 drawings and the complete six by eight payoffs. For each seed the designer trained for four passes over menus where the choice mattered. Supervision gives equal probability to tied winners. From this same starting point one branch optimizes expected score against a fixed uniform opponent. The other updates both players simultaneously using the exact expected reward and separate regularization terms. Both branches use six passes over the complete training set. The adversary is held fixed when differentiating the designer and vice versa. [Rules](settings.json) · [Optimizer](shims.json) · [Training](training.json) · [Predictions](choices.json)

Each adapter has **331,776 learned values**. Rank-16 LoRA affects the query, key, value and output projections of block 36. The MXFP4 base and vocabulary stay frozen. Each request is padded on the right to 384 tokens. The first 35 blocks run one request at a time. Training uses batches of up to 16 for the final block. Deployment uses one request throughout. Changes in numerical precision, software or hardware may affect the selected code.

The underlying geometries derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Retain the source notices in the [data release](https://huggingface.co/datasets/nicktitterton/atompile/tree/sectors/provenance).
