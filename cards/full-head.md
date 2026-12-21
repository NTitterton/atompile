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

The [selection record](selection.json) includes learning curves and the scores for three individual policies on 384 validation prompts. Use the best mean credited delivery across all validation requests, counting failures. The artifact is a single model. The three-model average is evaluated separately. Older adapters also used other tasks and objectives.

## Limits

The [replay](replay.json) compares the expanded weights with the fitted policy at recorded prompt states. Scaling the low-rank factors during export and using a different base inference kernel can affect close decisions. The direct comparison uses the exact prompt template in the example.

This work uses rigid-body simulations with prescribed drive motion. These tests establish no guarantee of stability, fabrication, thermal behavior or safety in a physical device. Keep this research package private pending review of licenses and publication terms. See [the training digests](report.json) and [the manifest](manifest.json).
