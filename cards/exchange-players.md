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
# nanoLLM · Move a carbon chain

These twelve GPT-OSS-120B adapters score carbon exchanges in hydrocarbon gears or choose a direction in which to test the edited shape. A designer rates separate chains. Choose the highest scoring legal pair with the same number of sites removed and restored. Each pair preserves composition, carbon bond count and mass.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/open-exchange.md) · [Try a player](https://github.com/NTitterton/atompile/blob/main/docs/open-exchange.md#try-an-exchange-player) · [Machine data](https://huggingface.co/datasets/nicktitterton/atompile/tree/open-exchange) · [Example](example.json) · [Results](results.json)

**The list-based policies did poorly on new exchanges.** Across 440 evaluation drawings, the designer trained in self-play met the 0.2% gain in all eight directions on 66 of 1,320 choices (5%), down from 66.63% on its training drawings. Supervision alone reached 16.06% on evaluation. A cheap physical estimate reached 73.41%. The mean score on the weakest gain fell by 0.04860 from supervision to self-play, with a drop in all three seeds. These are ideal spring tests on a single family. Use these adapters as reproducible baselines.

## Use the readout

Use the [player](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/play_exchange.py) to recover a stored decision or recompute it with the original checkpoint on CUDA. Select adapters by seed and role using [architecture.json](architecture.json).

| Role | Seed 2731503 | Seeds 2731504 and 2731505 |
| --- | --- | --- |
| Supervised designer | `supervised/` | `<seed>/supervised/` |
| Designer under uniform attacks | `direct/` | `<seed>/direct/` |
| Self-play designer | Root | `<seed>/league/` |
| Self-play tester | `tester/` | `<seed>/tester/` |

Load one adapter at a time. Each request starts with the instruction in the user template. Append all chain descriptions then the tester marker without inserting answers. Read the difference between A and B logits at the question mark on each chain. Sum the two scores in float64 for each legal cut and fill. Keep the first maximum in physical order. For the tester, subtract the unchanged base scores from the eight tester logits at the final question mark in float32, then take the first maximum.

Each rank-16 LoRA adapter has 331,776 trainable values on the four attention projections of block 36. After four passes imitating the best worst-sector gains, start two branches from those weights. Train for six passes per branch against a uniform or updated tester. Each update uses the full expected reward over all legal pairs and all eight attacks. Three seeds give nine designers and three testers.

Evaluation uses one request at a time with right padding to 1,280 tokens. A different batch, tokenizer or precision may change the decision. The model sees known parent gears with new exchanges. These static spring responses do not establish atomistic performance, working gear motion or experimental durability.

[Training history](training.json) · [Frozen choices](choices.json) · [Data and upstream notices](https://huggingface.co/datasets/nicktitterton/atompile/tree/open-exchange/provenance) · [Tom Moore's original drawings](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3)
