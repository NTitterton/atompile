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
# nanoLLM · Neighbor Players

Choose one of 48 equal-mass repairs for a 16-tooth follower after observing 128 starts against an 8-tooth driver. A fitted rule predicts the change in successful starts from cuts up to two teeth away. GPT-OSS-120B adjusts the estimate. Keep the proposal only if simulation measures a positive net gain.

[First decision](example.json) · [Run the reader](https://github.com/NTitterton/atompile/blob/main/docs/neighbor-repairs.md#try-the-corrected-designer) · [Evaluation tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/neighbor-repairs) · [Training trials](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs/data/trials/train) · [Results](results.json)

**Work in progress.** Self-play gained 1,922 passing starts on 512 fresh drafts. The local estimate alone gained 1,919. Requiring each pass at two finer steps put the estimate ahead by 18. Both methods picked the same four edits for the direct simulation. They recovered 37 starts and lost eight. These trials offer no evidence of an advantage from adding the adapters to the rule.

## Reproduce a proposal

The [336 local coefficients](prior.json) are part of the designer. The root contains the first self-play seed, 2731503, selected before measuring the new repairs. Each of three seeds has one supervised designer, one designer trained against a uniform tester, a self-play designer and a learned tester. These are rank-16 LoRA adapters on the four attention projections in the final transformer block. Load them individually on the pinned GPT-OSS-120B checkpoint.

1. Use the [template, 17 markers and digit IDs](architecture.json). Append all markers once to the prompt. Read logits at each marker for the frozen model and the chosen adapter. Omit the digit already present on each tooth.
2. Subtract the frozen digit logit in float32. Apply the hyperbolic tangent in float64, then add twice the signed estimate of net starts gained. The learned correction is bounded by half a start in either direction.
3. Choose the highest of the 48 scores, breaking ties by tooth then digit. Average log probabilities across the three self-play seeds to obtain the ensemble. The tester uses the changes in eight digit logits at the last marker and chooses a condition.
4. Use the CPU example in the reader to inspect how much each local term contributed to the estimate. The public decisions also include the old policies as controls. This branch carries the twelve newly trained adapters.

## Limits

The 512 evaluation drawings differ from the 512 used to fit the local rule and train the adapters. The 20 fs screen approximates rigid contacts. Finer estimates cover three selected policies. Direct checks cover four requests. One successful edit can still lose starts that originally worked. These models cannot validate a device, assembly method or operating lifetime. The original drawings derive from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts). See the evaluation tables for attribution.

The [base checkpoint](https://huggingface.co/openai/gpt-oss-120b) and the [data](https://huggingface.co/datasets/nicktitterton/atompile) retain their own terms. Copyright 2026 Nick Titterton. New adapters under Apache 2.0.
