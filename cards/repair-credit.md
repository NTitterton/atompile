---
base_model: openai/gpt-oss-120b
library_name: peft
datasets:
- nicktitterton/atompile
language:
- en
tags:
- lora
- reinforcement-learning
- materials-science
- safetensors
---
# nanoLLM · Learning from measured edits

Can the way we select a repair example change what a large model learns? Each of three alternative adapters for [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) takes the same observations of a simulated transmission. It emits six consecutive three-digit numbers. The first diagnoses the failure. The others specify both tooth cuts, two changes to shaft position and one change to starting angle.

| Policy | PEFT directory | Mechanical targets |
| --- | --- | --- |
| `gain` | Root | Commands that improved the simulator score when executed exactly |
| `random` | `random/` | Same number by training seed, search strategy and diagnosis, drawn by deterministic hash |
| `preference` | `preference/` | Start from Gain and optimize preferences between two self-play replies on the same input, holding diagnosis fixed |

The two supervised policies see 2,304 labeled diagnoses and 1,147 labeled commands. They share 621 commands. The [training study](https://github.com/NTitterton/atompile/blob/main/docs/repair-credit.md) describes the controls, comparison with the original model, and the reference policy for preference training. The root policy is the one named in the primary comparison. Use **one** policy per fresh base. Every folder contains a complete independent adapter, including the preference model.

## What happened after remounting?

On the same 96 [held-out installations](https://github.com/NTitterton/atompile/blob/main/docs/repair-credit.md#did-filtering-help-after-remounting), Random passed 292 of 384 launches, Gain passed 290 and Preference passed 287. The paired difference in the score for Gain minus Random was −0.00942 with a 90% interval of [−0.02156, +0.00160]. Gain raised the score in 18 cases and lowered it in 10. The two models selected identical builds in the other 68. These results give no clear advantage to filtering the demonstrations. The interval measures installation variation at fixed weights.

## Run a repair

Use the [project checkout](https://github.com/NTitterton/atompile), native kernels, [GPU environment](https://github.com/NTitterton/atompile/blob/main/docs/training.md#execution) and pinned base checkpoint. The model only works with the [six field masks and observation format](https://github.com/NTitterton/atompile/blob/main/docs/repairs.md#six-numbers-for-a-repair). Keep the space between numbers empty. The two-step controller measures each choice before it asks for another one.

```sh
python scripts/download_experiments.py repair-credit
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh scripts/build-contacts.sh
PIN=$(python -c 'import json; print(json.load(open("reports/experiments.json"))["snapshots"]["repair-credit"]["sha256"])')
python scripts/workshop/design.py runs/try-gain --policy gain --model-sha256 "$PIN" --refine
```

For an existing Transformers base, pass the downloaded `artifacts/experiments/repair-credit` folder and `policy="preference"`, `"gain"` or `"random"` to [RepairPolicy](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#use-an-existing-transformers-model). Use the current model manifest digest.

To reproduce the example actions on CPU, run `nanollm repair runs/try-example --example artifacts/experiments/repair-credit/example.json --policy preference`. This replays the two stored edits under the simulator. It needs no base model. Small numerical changes can alter measured outcomes.

## Scope and credit

Each policy adapts the attention projections of block 35 and the output for the 61 number tokens. The compact factors have 851,776 learned entries. PEFT expands the output factor to the full vocabulary with zero rows outside this set. The base model remains frozen. Do not treat these models as general atomistic simulators. The study tests one rigid gear family, two edit attempts and one split. A simulated pass cannot establish experimental stability, fabrication or useful service life.

New weights are released under Apache 2.0 by Nick Titterton. Keep the base model's notices and credit Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) for the drawings. See [Rafailov et al.](https://arxiv.org/abs/2305.18290) for direct preference optimization.
