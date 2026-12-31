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
# nanoLLM · Bounded Chains

Which opening in a gear should give up a chain of carbon, and where should it go? The designer can revise a physical estimate by a limited amount. This keeps a strong preference intact while allowing the model to choose between nearly equal proposals. A second player learns which sector of the gear to push.

[Run an example](https://github.com/NTitterton/atompile/blob/main/docs/bounded-chains.md#try-the-bounded-designer) · [Training games](https://huggingface.co/datasets/nicktitterton/atompile/tree/open-exchange) · [One proposal](example.json) · [All comparisons](results.json)

**Work in progress.** The first test used 96 new wheels, each with 20 possible carbon exchanges. Across three seeds, self-play with the limit passed 131 of 288 attempts. The fixed physical prior passed 44 of 96, equivalent to 132 of 288. The mean change in weakest-sector score from that prior was −0.00239. The unrestricted control passed 111 of 288. A pass means at least 0.2% more stiffness in every sector in a linear spring model. These tests give no direct evidence about motion or manufacturability.

## What to download

The root adapter is the first self-play seed (2731503). The [other eleven adapters](bounded) include the supervised and uniform-opponent controls and all three testers. The [configuration](architecture.json) maps each role and seed to its files. Each adapter contains 331,776 parameters in the final attention block of GPT-OSS-120B. Use the base weights from revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. The unmodified logits are part of the calculation.

The [stored scores](logits/unshared.safetensors) cover 2,508 unique chain descriptions in 96 previously unseen interiors. That table also contains the [guided comparison](https://huggingface.co/nicktitterton/nanollm/tree/chain-players). A separate [shared-context run](logits/shared.safetensors) checks sensitivity to numerical differences. Training and test examples are public. Keep the complete menus together when studying generalization.

## Choose one move

Use the [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/limited_lookup.py) to encode each legal cut and fill. Compute the A minus B logit contrast for each description on both models. Subtract the original contrast in float32. In float64 add `0.25 × tanh(difference / 4)` to the fixed estimate. Sum the two scores per exchange and select the first maximum. The opposing policy averages its eight changes in logits over all the endpoint occurrences in canonical order.

A higher estimated stiffness on eight sectors is a screening result. The evaluator also checks a shifted grid with the **same** proposal. Neither grid tests a spinning gear, fracture or fatigue.

The [base model](https://huggingface.co/openai/gpt-oss-120b) and [AtomPile source data](https://huggingface.co/datasets/nicktitterton/atompile) retain their original terms. New adapters © 2026 Nick Titterton under Apache 2.0. Designs derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3).
