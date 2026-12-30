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
# nanoLLM · Single Chains

Move carbon from one place to another on a hollow gear, keeping the same composition. A GPT-OSS-120B designer scores each removable or restorable chain. Its opponent chooses a sector of the rim to load. Each chain gets a separate context so its rating stays fixed when the list is shuffled.

[Try it on a CPU](https://github.com/NTitterton/atompile/blob/main/docs/single-chains.md#choose-two-chains-on-a-cpu) · [Open Exchange tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/open-exchange) · [One decision](example.json) · [Grades](results.json)

**Work in progress.** The ranking stayed fixed under all three presentation orders. **The trained designers did poorly on new exchanges.** The prior alone met all eight stiffness targets on 318/440 evaluation drawings (72.27%). Guided self-play passed 38/1,320 times with shared prompts (2.88%) and 26/1,320 times with full independent inputs (1.97%). See the [comparison](https://github.com/NTitterton/atompile/blob/main/docs/single-chains.md#did-an-independent-context-fix-the-choice) before using these research baselines.

## What this predicts

The 440 evaluation drawings allow 114,207 exchanges. The reward uses the change in the weakest sector under a static spring model. A gain on that score still needs separate checks of deflection, recovery, launch and drive performance. The parent shapes were familiar. The split excluded training pairs of actual carbon paths. Individual descriptions may still repeat across splits. The geometry comes from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts).

The first guided self-play seed is at the root. [Architecture](architecture.json) maps all 24 GPT-OSS-120B adapters to their folders. The two starting rules each have three seeds, a supervised designer, a designer trained against uniformly distributed loads, a self-play designer and a learned tester. Each adapter changes 331,776 parameters in the four attention projections of the final block.

## How to use a score

For each of the [4,109 distinct codes](codes.json), the network sees a 127-token header and a six-token description of a chain. Read the designer at the final question mark. Append three more tokens for the tester. The supervised designer learns which pair yields the largest gain on the weakest sector. Its self-play descendant also learns to handle a load chosen by the opposing model.

Subtract the original A minus B logit difference from the adapted one using float32. The guided version adds a fixed estimate from the code in float64. Score a legal exchange by the sum of its two chain scores. A tie goes to the first pair in physical order. The tester uses its eight logits minus the originals and averages over the listed chains, preserving multiplicity. Use the [decoder](https://github.com/NTitterton/atompile/blob/main/src/atompile/chain_lookup.py) with the actual list of legal moves.

Compare the saved outputs [with one shared header](logits/shared.safetensors) and [with an independent header for every code](logits/unshared.safetensors). Those values are sufficient for new combinations of known codes. [Live inference](https://github.com/NTitterton/atompile/blob/main/docs/single-chains.md#predict-an-exchange-on-a-new-drawing) needs the pinned base checkpoint. It can also score new codes.

The [base checkpoint](https://huggingface.co/openai/gpt-oss-120b) and the [data](https://huggingface.co/datasets/nicktitterton/atompile) retain their own terms. Copyright 2026 Nick Titterton. New adapters under Apache 2.0.
