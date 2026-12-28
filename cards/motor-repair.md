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
# nanoLLM · Repair under a steady torque

This specialized GPT-OSS-120B adapter reads four simulated starts of a rigid S8–H16 hydrocarbon gear pair. It suggests **one edit**. Both shafts can accelerate. The motor supplies a constant input torque and the follower drives a viscous load. Look at the [first example](example.json) for a complete prompt, answer and trajectories.

The adapter has 851,776 trainable parameters, starting from the [supervised repair weights](https://huggingface.co/nicktitterton/nanollm/tree/repair/imitation). Its 24 rounds of [self-play](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md) use 5,760 launches. Each round updates the attention and output factors of the designer and the policy of a competing installation tester. The exported policy is the last update. The adapter includes all changes from the base. Load it alone on the [pinned GPT-OSS release](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a).

## What to do with six numbers

Use the chat template and six separate token masks from [the architecture file](architecture.json). Each field has exactly three digits. The first is a fault code. Code 007 includes failures in **average speed and late speed** as well as the gear ratio. The next two fields are complete cut IDs. The remaining fields specify increments to the shaft spacing, axial offset and tooth register. The diagnosis never changes the physical test. The two input directions and two starting speeds always use the same installation.

[Training history](league.json) · [All committed edits](selection.json) · [Measured outcomes](results.json) · [Motor League dataset](https://huggingface.co/datasets/nicktitterton/atompile/tree/motor-league)

## Check a decision on CPU

Run these commands in the [source checkout](https://github.com/NTitterton/atompile) with the training and Hub extras. The first replay compares the conditioning measurements, greedy edit, geometry, contacts at the retained states and scores without loading base model weights. The observation command simulates a new prompt using an example brief.

```sh
python scripts/download_experiments.py motor-repair
sh scripts/build-contacts.sh
python scripts/workshop/motor_editor.py --replay artifacts/experiments/motor-repair/example.json
python scripts/workshop/motor_editor.py --observe --request examples/briefs/repair.json
```

## Request a new repair

Use the [inference instructions](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md#ask-for-a-repair-under-steady-torque) with a local GPU checkpoint. Either use the expanded PEFT weights or load the compact factors in `compact/motor.safetensors`. Measure the resulting geometry. The model can still reduce reliability or leave a machine unchanged. The reported work fractions are mechanical measurements in one rigid simulation and leave out material damping, bearings and electrical losses. A pass does not demonstrate manufacturing feasibility or operational safety.
