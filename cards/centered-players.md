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
# nanoLLM · Centered Players

Choose an equal-mass edit to a gear after reading its launch report. A geometric estimate predicts the change in passing starts and GPT-OSS-120B corrects it. A designer trained in self-play makes the proposal while a tester challenges a particular starting condition. The same model can make a different choice when a previous edit failed, because that action is no longer available.

[Example on turn two](example.json) · [Run the reader](https://github.com/NTitterton/atompile/blob/main/docs/three-repairs.md#try-a-centered-designer) · [Evaluation tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-paths) · [Training trials](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs/data/trials/train) · [Results](results.json)

**Work in progress.** After three attempts on each of 128 new drawings, centered self-play gained 867 starts, the original correction 881 and the local estimate 886 at the 20 fs screen. Recomputing the estimate beat keeping its order fixed. Centering did not establish an advantage over the earlier training rule.

With shorter steps the centered ensemble gained 792 starts on the estimated contact grid, the earlier correction 828 and the local rule 834. A separate check with direct forces covered only the first draft. The centered designer's third repair rescued six starts but broke six others. The draft remained in place.

## Reproduce the second choice

The [336 local coefficients](prior.json) are part of the designer. The root contains the first self-play seed, 2731503, selected before measuring the new repairs. Each of three seeds has one supervised designer, one designer trained against a uniform tester, a self-play designer and a learned tester. These are rank-16 LoRA adapters on the four attention projections in the final transformer block. Load them individually on the pinned GPT-OSS-120B checkpoint.

1. Use the [template, 17 markers and digit IDs](architecture.json). Append all markers once to the prompt. Read logits at each marker for the frozen model and the chosen adapter. Omit the digit already present on each tooth.
2. Subtract frozen logits in float32. Convert to float64 and subtract the mean of these differences over the 48 legal actions. Take the hyperbolic tangent and add twice the signed geometric estimate. Each correction contributes at most half a start in either direction.
3. Normalize the 48 scores to log probabilities before masking. Average these across the three league seeds. Choose the highest remaining score, breaking ties by tooth then digit. The tester takes the largest change over eight condition logits at its own marker.
4. In the example, action 31 already failed to improve the original gear. Exclude it and choose 32. The scores are unchanged. The path then advances only after the simulator has graded the new gear.

The archive includes scores for the frozen model, all twelve adapters and the three [earlier self-play controls](https://huggingface.co/nicktitterton/nanollm/tree/neighbor-players). The earlier adapters are separate. The [input records](questions.json) cover 391 distinct prompts as they were first encountered. Preserve the partial final groups exactly for a GPU replay.

## Limits

The trained head chooses among 48 legal substitutions on a specific gear family. It needs the fitted coefficients, prompt, base model and action mask. A plain chat request does not supply these. The reported improvements are counts of simulated launches under a nominal 925 pN nm brake and the two specified motor controls. Only the first draft received direct replay of the three specified paths. The original drawings derive from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts). See the evaluation tables for attribution.

The [base checkpoint](https://huggingface.co/openai/gpt-oss-120b) and the [data](https://huggingface.co/datasets/nicktitterton/atompile) retain their own terms. Copyright 2026 Nick Titterton. New adapters under Apache 2.0.
