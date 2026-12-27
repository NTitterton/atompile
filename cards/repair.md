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
# nanoLLM · Two attempts at repairing a gear pair

This experimental adapter reads a machine specification and four simulated launches. It emits an 18-digit command for a rigid hydrocarbon transmission. Use it with the [repair simulator](https://github.com/NTitterton/atompile/blob/main/docs/repairs.md#make-two-edits-on-a-cpu) and the pinned [GPT-OSS-120B checkpoint](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). It has no open-ended dialogue training in this project.

## What happened after a fresh installation?

Each of 96 requests had four simulated launches. The original GPT-OSS-120B passed 215 of 384 starts. The supervised adapter passed 281 and the self-play adapter passed 294. An engineering rule passed 308. The rule sets the tooth cuts and moves the shafts.

The [paired score](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#did-self-play-improve-repairs) rose from 0.3182 to 0.4227 to 0.4389. The self-play gain over supervision was +0.0162 with a 90% interval of −0.0039 to +0.0377. The two trained models picked the same machine on 88 requests. Where both passed, average energy delivery was identical. **Use this checkpoint as an experimental repair policy.** Try the simple baselines on your own load and tolerances too.

[Training and test data](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) · [Frozen decisions](selection.json) · [Test scores](results.json)

## Run the model

From a checkout of [nanoLLM](https://github.com/NTitterton/atompile), use the [training environment](https://github.com/NTitterton/atompile/blob/main/docs/training.md#execution) and [streaming decoder](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#export-and-load-the-adapter). The downloader checks the files against the public manifest. The local copy uses the original card. This Hub branch adds licensing and publication details.

```sh
python scripts/download_experiments.py repair
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PIN=$(python -c 'import json; print(json.load(open("reports/experiments.json"))["snapshots"]["repair"]["sha256"])')
sh scripts/build-contacts.sh
python scripts/workshop/design.py runs/machine --model-sha256 "$PIN" --refine
```

For a CPU-only example run `nanollm repair runs/replay --example artifacts/experiments/repair/example.json --policy league`. This uses the saved actions from the first evaluation installation and integrates the motion again. No language model runs in that mode.

If you already have the pinned GPT-OSS-120B loaded with Transformers, [attach either PEFT adapter](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#use-an-existing-transformers-model) and run two edits with the same simulator. The [CPU check](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#check-the-peft-layout-on-cpu) verifies the adapter tensors against the 36-layer module layout and compares the two tokenizers on the example prompts.

## What the files mean

The standard PEFT adapter in the root is the final self-play checkpoint. The `imitation` directory is the selected supervised adapter. Load one at a time on the unmodified base. The `compact` directory stores the same factors with the 201,027 unused rows removed from the output update. Rank-32 LoRA adapts attention Q/K/V/O in layer 35. Rank-64 LoRA adapts 61 output rows. These are 851,776 trained values in each model.

The [architecture](architecture.json) gives the exact prompt template, allowed numbers, token IDs and mounting increments. Fill the template's `{prompt}` field with the latest simulator prompt. Perform six greedy causal decoding steps. At each step restrict the logits to token IDs obtained by looking up the current field's legal numbers in `grammar.token_ids`. The 18 characters give the diagnosed fault, two complete cut codes, two translation indices and the change of register. Rebuild the assembly after the first reply, measure the result and use a fresh prompt for the second edit. Keep the best of the initial machine and two proposals, ties to earliest. A failing launch earns zero credited delivery.

[Supervised learning](supervised.json) uses 2,304 decisions from two seeds in a separate game. A third seed provides 1,152 decisions for epoch selection. [Live self-play](league.json) uses 24 rounds on 12 lineages with four proposals per parent. [Selection](selection.json) freezes the choices before comparing the same duty with fresh installation errors. See the [measurement report](results.json) and [method](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md).

All measurements concern S8–H16 rigid gears under a prescribed drive speed. Transfer changes the installation on a familiar family of gears. A high score does not establish stable chemistry, useful life, safe operation or manufacturability. The model can choose a bad design or misidentify the reason for failure. Keep a separate mechanical check for every build.
