---
base_model: openai/gpt-oss-120b
base_model_relation: adapter
library_name: peft
language:
- en
tags:
- lora
- gpt-oss
- materials-science
- reinforcement-learning
---

# Does changing the placement teacher help?

This private experiment changes the training labels for a mechanical placement game. Its rank-64 LoRA acts on the output layer of [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). All transformer states were computed by the frozen full model. We fitted 249,984 parameters on the saved final prompt states. Only 1,026 rows of the vocabulary can change. Load this checkpoint directly on its original base.

For the main comparison we kept the 8,563 training prompts identical. Replacing the nominal teacher with a teacher that survives the entire short stress suite raised the mean supervised score from 0.4247 to 0.4347. After self-play and validation selection it fell from 0.4393 to 0.4337. The averages cover three paired seeds, 512 bearing and 1,920 gear requests. A separate v1 attention adapter scored 0.4592 on the same mechanical test, and remains the recommended placement model.

## Which checkpoint is this?

The [validation selection](selection.json) chose the all-condition teacher on solvable requests, seed 617, after one epoch of self-play. Each league epoch samples 16 matches for each of 13,008 training requests. This checkpoint passed all the short conditions on 501 of 512 bearings, 155 of 960 static gears and 87 of 960 moving gears. It chose a legal code without masking on all 2,432 test requests. Legality only indicates that the output addresses a candidate in the menu.

## Use

The [example](example.json) contains the first moving request in the test shard. Feed only its `input_ids` to the model. At the final position get the logits for `allowed_token_ids`, take the highest score and return the corresponding string in `menu`. Preserve leading zeros. Use the physical interpretation in the prompt. The `reference` entry records the chosen code and its simulator grades. Keep it out of the model input.

Scores use the original packed forward pass and floating-point adapter update. Different kernels and numeric formats can affect rankings. We [verified](replay.json) the expanded PEFT projection against the compact training factors using the stored final states. The experiment does not verify a new end-to-end inference runtime.

## Limits

These are fixed menus, simple mechanics and previously examined test geometries. No claim of stability outside the simulated conditions or of physical manufacture follows from a pass. Use [the report](report.json) to compare all five training recipes. The [settings](settings.json) include the data fingerprints and selection weights. [File digests](manifest.json) cover the adapter and study records. The source snapshots and base weights are separate. Keep this research package private pending license and publication review.
