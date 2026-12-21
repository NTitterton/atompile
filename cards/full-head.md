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

# GPT-OSS gear placement over a full engagement cycle

This experimental LoRA chooses one of 75 placements for a pair of hydrocarbon gears. It changes 75 rows of the language model output using 189,120 trainable parameters. Load it alone on the [original GPT-OSS-120B revision](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). The fixed transformer supplies the prompt representation. Keep the output update in float32 for comparisons.

## Using the adapter

Start with [the example](example.json). Send `input_ids` to the model and find the last position’s logits at `allowed_token_ids`. Pick the corresponding string in `menu`. Preserve leading zeros. Only these 75 tokens are legal. A request gives a span and axial mounting grid, three allowed tooth offsets, and one trial observation. The three digits select the indices in those lists. These codes depend on the printed grid.

The example includes a reference prediction to check the implementation. It gives no guarantee of transmission. Do not include it in the input. The model is specialized for these single-token requests. Free-form text generation and other kinds of gear design are outside this evaluation.

## Training and choice

The [training protocol](settings.json) uses the Full Turns simulation data. The first 4,800 prompts teach a distribution over placements. Self-play uses 4,800 other prompts and 16 sampled matches per prompt for eight epochs. Each action faces nominal conditions, two mounting perturbations and a reversal. Failed conditions receive zero delivery. Both players face the same four cases.

The [selection record](selection.json) includes learning curves and the scores for three individual policies on 384 validation prompts. Use the best mean credited delivery across all validation requests, counting failures. The default PEFT adapter is a single model. The three-model average is evaluated separately. Older adapters also used other tasks and objectives.

**This export uses seed 8029.** Its 384 validation proposals passed 314 of 1,536 individual operating conditions. Twenty proposals passed all four. Its mean load work fraction, assigning zero to failures, was 13.67%. These measurements determined the choice of seed. The [experiment report](https://github.com/NTitterton/atompile/blob/main/docs/full-turns.md) separates validation from the reserved test, and compares the adapter with policies that read positions directly.

Both tested computers recovered every placement decision from the [18 earlier](https://github.com/NTitterton/atompile/blob/main/reports/peft-replay.json) and [12 full-cycle adapters](https://github.com/NTitterton/atompile/blob/main/reports/peft-cycles.json) using PEFT and the archived prompt states. In a separate double-precision calculation one supervised control (`full.sft`, seed 8029) changed one of its 960 first choices. The [precision check](https://github.com/NTitterton/atompile/blob/main/reports/heads-cycles.json) gives the request ID and both codes. The selected league policy had no such change.

## Replaying decisions or using a different seed

The [AtomPile checkout](https://github.com/NTitterton/atompile) supplies an offline reader, all 960 test prompts and their saved GPT-OSS final states. Use a local installation of the project and a downloaded copy of this branch in `full-head`. The first command runs the selected PEFT adapter. The next two restore a short-horizon supervised control and check one of its predictions.

```sh
nanollm turns replay --adapter full-head --index 3
nanollm turns expand my-adapter --controls full-head/controls --policy short.sft --seed 617
nanollm turns replay --adapter my-adapter --index 3
```

The three files under `controls` store 30 compact weight sets. Each arm has seeds 617, 1279 and 8029. The expansion command converts a single one to the same PEFT layout as the selected adapter. Do not pass the compact files themselves to PEFT.

| Source of feedback | Available checkpoints |
| --- | --- |
| Short simulation | `short.sft`, `short.league` |
| Direct full-cycle simulation | `full.sft`, `full.league`, `full.direct`, `short.transfer` |
| Estimated full cycles using linear interpolation | `original.sft`, `original.league` |
| Estimated full cycles using log energy and force derivatives | `log.sft`, `log.league` |

`short.transfer` uses short supervision and direct full-cycle self-play. `full.direct` uses the full-cycle reward with no opponent. The estimated-reward variants are [separate controls](https://github.com/NTitterton/atompile/blob/main/docs/fast-turns.md) for training on physical approximations. See the [replay guide](https://github.com/NTitterton/atompile/blob/main/docs/full-turns.md#replay-gpt-oss-on-a-cpu) for the difference between probability mass and physical performance.

## Limits

The [replay](replay.json) compares the expanded weights with the fitted policy at recorded prompt states. Scaling the low-rank factors during export and using a different base inference kernel can affect close decisions. The direct comparison uses the exact prompt template in the example.

This work uses rigid-body simulations with prescribed drive motion. These tests establish no guarantee of stability, fabrication, thermal behavior or safety in a physical device. See [the training digests](report.json) and [the manifest](manifest.json).
