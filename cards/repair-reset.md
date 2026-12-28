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
# nanoLLM · Repair after two-round training episodes

A GPT-OSS-120B adapter for editing a simulated hydrocarbon transmission. It reads the current shape, mounting, load, nearest contact and four launches. Its six three-digit numbers name a diagnosis, two complete cuts, two shifts and a register change. Use the exact [grammar](architecture.json) with the [pinned base](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). The adapter has 851,776 trained parameters. Its task is specialized and its output vocabulary restricted.

## What changed in training?

After [supervised learning](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#what-did-the-supervised-model-learn), the designer and tester play 24 rounds. Every two rounds the same six machines return to the workshop. Both players keep their learned parameters and optimizer history. A [comparison policy](https://huggingface.co/nicktitterton/nanollm/tree/repair) shares the first two updates and continues with the best builds from the previous round. Each training condition includes 5,760 simulated launches. The combined budget is 11,040 launches because 480 are shared.

[Study design](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#does-returning-to-the-starting-machines-help) · [Training record](league.json) · [Committed choices](selection.json) · [Paired tests](results.json)

## How did it do?

On 96 requests with a changed installation, the reset policy passed 286 of 384 starts. The uninterrupted policy passed 249 and the supervised adapter passed 246. The paired score gain over uninterrupted self-play was 0.05174 with a 90% interval of [0.03072, 0.07442]. The policies differed on 12 decisions and the reset policy scored higher on all 12. They transferred exactly the same work on the 249 starts they both passed.

**A simple rule reproduced all 96 choices.** Keep the opening mounting and try the intact driver with cut 059 on the follower. Make the switch only if the score improves on the first installation. Always installing that pair passed 313 starts after remounting. This [control](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#did-the-reset-policy-reproduce-a-single-cut-rule) uses knowledge of the family. The experiment shows a benefit of short training episodes for this adapter. It gives no evidence of general repair skill across unseen gear families.

## Try a repair

Use the [project checkout](https://github.com/NTitterton/atompile) with the Hub and training extras. The first example uses saved commands from session 96, the first request in this comparison. The CPU simulator remeasures all three machines. To ask the model for new commands, follow the [GPU instructions](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#export-and-load-the-adapter) and use the second command block.

```sh
python scripts/download_experiments.py repair-reset
nanollm repair runs/replay-reset --example artifacts/experiments/repair-reset/example.json --policy reset
```

```sh
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PIN=$(python -c 'import json; print(json.load(open("reports/experiments.json"))["snapshots"]["repair-reset"]["sha256"])')
sh scripts/build-contacts.sh
python scripts/workshop/design.py runs/new-reset --policy reset --model-sha256 "$PIN" --refine
```

Load either the standard PEFT adapter or the equivalent `compact/reset.safetensors` on the unchanged base. Do not stack other repair adapters. The compact file contains the final-layer attention updates and the 61 active output rows. The simulator applies the model's two edits in order and returns the best measured build, including the original.

A single study on S8–H16 tests the effect of the training schedule. Both models can make poor proposals. Passing two directions and two starting speeds in the rigid simulator does not establish chemical stability, mechanical lifetime or readiness to build.
