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
# nanoLLM · Choose sixteen individual teeth

These twelve LoRA adapters for GPT-OSS-120B propose sixteen cuts at once, or choose one signed load to expose an error in the input reaction. Each pair of players sees the same request. Neither sees the other's decision. All designs use one family of hydrocarbon gears.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/whole-pattern.md) · [Run a designer](https://github.com/NTitterton/atompile/blob/main/docs/pattern-tables.md#run-a-designer) · [Machine data](https://huggingface.co/datasets/nicktitterton/atompile/tree/whole-pattern) · [Example](example.json) · [Results](results.json)

In 480 public test requests across four new shaft offsets, the average worst-load cost fell **3.42%** from supervision to self-play (35,734.17 to 34,510.53 in squared pN nm, three seeds). Training against uniform loads did better at 33,890.71. The unchanged model scored 33,284.54. A simple repeated nominal tooth scored 33,306.89. With the measurements available, optimizing all sixteen cuts gave 2.60% less mean cost than optimizing a single repeated cut. These comparisons apply to the stationary test grid. [Finer sampling changed an earlier ranking](https://github.com/NTitterton/atompile/blob/main/docs/mixed-teeth.md#what-happened-between-the-sampled-angles). Smoothness does not establish transmission efficiency or operation under deformation.

## Use the trained readout

Use the [player](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/design_pattern.py) to reproduce the first submission on CPU or start a fresh computation on a CUDA host. See the [replay guide](https://github.com/NTitterton/atompile/blob/main/docs/pattern-tables.md#check-the-adapters) for checkpoint placement and manifest verification.

| Role | Seed 2731503 | Seeds 2731504 and 2731505 |
| --- | --- | --- |
| Supervised designer | `supervised/` | `<seed>/supervised/` |
| Designer under uniform loads | `direct/` | `<seed>/direct/` |
| Self-play designer | Root | `<seed>/league/` |
| Self-play tester | `tester/` | `<seed>/tester/` |

Load one adapter at a time on the pinned base. Append the seventeen markers in [architecture.json](architecture.json) to the rendered prompt in sequence without inserting answers. A designer reads four logits for digits 0 through 3 from each of the first sixteen positions. The tester reads eight digit logits at the last marker and subtracts the base model's corresponding logits in float32. Use the first maximum at each position. The surface codes specify which row to leave out at each tooth. The tester digit indexes the request's signed loads.

## How the adapters were fitted

Each adapter has 331,776 trainable values. Rank-16 LoRA acts on the attention projections of block 36. The first 35 blocks, token embeddings and output vocabulary stay fixed. At each seed the designer first imitates exact mean-cost winners for four passes over 1,024 requests. Both reward-based branches start from that checkpoint and run six more passes. In one the tester is uniform. In the other both players update from the expected cost with the other policy held fixed for each gradient. The expectation accounts for the full probability of imbalance.

All original scores use the 384-token width, groups of four through the frozen blocks and groups of sixteen through the final block. Different batch layouts, hardware or numerical precision can change logits. The 480 test requests interpolate new loads and four offset pairs for the same gear family. The rigid calculations measure torque error at stationary poses. They do not establish motion, energy efficiency or experimental feasibility.

[Training history](training.json) · [Frozen choices](choices.json) · [Data and upstream notices](https://huggingface.co/datasets/nicktitterton/atompile/tree/whole-pattern/provenance) · [Tom Moore's original drawings](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3)
