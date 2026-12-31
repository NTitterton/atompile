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
# nanoLLM · Start Players

Choose a single equal-mass gear edit from observations of the draft. Each question gives the cuts on 16 teeth and a 128-bit record of starts that passed under the nominal 925 pN nm load. Change one tooth, then test the result before accepting the edit. A separate tester chooses which of eight starting conditions to challenge during training.

[Read a saved example](example.json) · [Run the designer](https://github.com/NTitterton/atompile/blob/main/docs/launch-repair.md#choose-one-tooth-with-a-trained-player) · [Training games](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs) · [Results](results.json)

**Work in progress.** On 128 unseen drafts, the original GPT-OSS model gained 1.391 additional passing starts per draft after fallback. Supervised training raised that mean to 2.135 and self-play to 2.479. A uniform opponent scored 2.500 with the same number of designer updates. A simple table learned from training led at 3.320. The self-play ensemble combines the three seeds before choosing one repair and gained 2.508. These comparisons use a 20 fs estimate with a net improvement rule. A repair can lose some starts while gaining others. [Compare with the follow-up checks](https://github.com/NTitterton/atompile/blob/main/docs/launch-repair.md#which-wins-survived-both-steps).

## How to choose a repair

There are three seeds. Each has a supervised designer, a second designer trained on the exact uniform-opponent reward, a self-play designer and its tester. The root directory contains the first self-play designer, seed 2731503, chosen before grading. Paths and the 17 query markers are in [the architecture file](architecture.json). Each component is a rank-16 LoRA adapter on four attention projections of the final transformer layer. Use the pinned GPT-OSS-120B base model.

Append all query markers to the same rendered prompt with no intervening answers. For each tooth read logits for the four cut digits. Subtract the corresponding unmodified logits in float32 and skip the cut already on that tooth. Choose the maximum over all 48 changes, breaking ties by tooth then digit. To combine the self-play designers, average their log probabilities. The tester applies its own adapter and compares the logit changes for the eight digits at the last marker. Load one adapter at a time. A saved example can be decoded on CPU using the public questions and decisions tables.

## Limits

The new test set contains 128 drawings. The 16 familiar examples have separate results. The full training and comparison neighborhoods use an approximate rigid force field with a 20 fs step. Shorter steps and direct contact forces cover subsets of the work. These models rank edits and cannot certify a launch count, hardware reliability or performance on another machine family. The drawings derive from [Tom Moore's Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts). See the dataset for original licenses and notices.

The [base checkpoint](https://huggingface.co/openai/gpt-oss-120b) and the [data](https://huggingface.co/datasets/nicktitterton/atompile) retain their own terms. Copyright 2026 Nick Titterton. New adapters under Apache 2.0.
