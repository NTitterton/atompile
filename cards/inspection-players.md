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
# nanoLLM · Inspection Players

**Work in progress.** Choose an edit to a carbon gear. A second player can inspect just one previously successful launch for each proposed change. The aim is to find regressions before accepting a design.

[Run the example](https://github.com/NTitterton/atompile/blob/main/docs/one-inspection.md#try-the-inspection-players) · [Gear Inspections data](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-inspections) · [Selections](inspection-choices.json)

On 2,048 drafts, the self-play designer made 193 strict improvements with a single edit. The self-play tester detected 48,935 regressions in 98,304 proposals. A margin-aware ridge tester detected 52,781. This is a bounded gear-editing task. The model needs the historical estimates and the action constraints described below.

## Reading a proposal

Each draft has 16 teeth, three alternatives per tooth and a record of 128 original launches. The designer chooses one of 48 changes. The tester selects a specific original pass to check for each possible edit. The answers combine model scores with statistics fit on historical launch data. Replay them with the project reader to retain the legal-action restrictions and the original order of the starts.

The primary comparison covers 2,048 fresh neighborhoods under rigid-body simulation. Treat every edit of a given drawing as part of that same test case. A clean inspection covers one start. It cannot exclude losses elsewhere or establish sustained performance.

## Reuse the weights

The 18 LoRA adapters cover a designer and a tester. For each role there are three seeds and three settings. `supervised` learns from historical examples. `fixed` trains with a fixed opponent. `league` trains through self-play. Each adapter has 331,776 parameters in the attention projections of block 35, with rank 16 and alpha 32.

Use the [project code](https://github.com/NTitterton/atompile) with a pinned copy of [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) for new inputs. The reader can replay the published cases on a CPU from stored scores. The model expects the project’s structured encoder and scoring functions. Standard chat decoding does not implement this task. The base checkpoint is separate.

[Training](./inspection-fit.json) · [Example](./example.json)

New adapters © 2027 Nick Titterton, Apache 2.0. Accompanying original examples and measurements © Nick Titterton, CC BY 4.0. Source and base model terms apply. The gear designs derive from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Keep [the original notice](https://github.com/NTitterton/atompile/blob/main/third_party/Diamond_Machine_Parts.LICENSE) with derived drawings.
