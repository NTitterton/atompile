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
# nanoLLM · Which load should guide the next cut?

These twelve GPT-OSS-120B adapters use one more line in each prompt. Identify the two hardest loads on the existing gear and the difference in their costs. Then choose one of 432 trials. A separate opponent tries to limit the payoff by choosing one of eight signed loads.

[Compare both prompts](https://github.com/NTitterton/atompile/blob/main/docs/feedback-tables.md#run-a-designer) · [Study](https://github.com/NTitterton/atompile/blob/main/docs/load-feedback.md) · [Dataset](https://huggingface.co/datasets/nicktitterton/atompile/tree/load-feedback) · [Example](example.json) · [Scores](results.json)

**Public practice release, work in progress.** The extra line increased the self-play designer’s final worst cost by 4.829 (pN nm)² on 960 stationary requests with new offsets, averaged over three seeds. This is 5.82% of the plain model’s incremental improvement or 0.0145% of its final cost. On matched additive proposals, all testers identified the hardest load on 582 of 960 requests. Reusing the incumbent’s hardest load gave 734. The 960 requests share eight displacements and one gear family.

## Use the joint decoder

For each of sixteen positions, read the scores of codes 10 through 36. Each code changes this tooth and another one, two or three steps forward. Read eight possible tester choices at the last marker. The markers and token IDs live in [the architecture](architecture.json). Use [the provided player](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/feedback_designer.py).

1. Compute unmodified GPT-OSS scores on the same batch. Use the special tokens and right padding to 400 tokens on both prompts.
2. For each role subtract the frozen scores in float32. Use separate adapters. Add the physical prior to the designer in float64. Normalize over all 432 trials jointly. Use the greatest score, breaking ties by the additive peak, sum and drawing number.
3. Measure the selected trial and compare to the best drawing guaranteed by the original 49 measurements. A rejected trial earns zero. The tester influences training reward. Reported performance always measures the largest cost across all eight loads.

The first self-play seed, 2731503, is at the root. The other roles have separate folders. Each player updates 331,776 parameters in four attention projections of the last decoder block. Four supervised epochs precede separate six-epoch branches against uniform and learned opponents. The [training report](training.json) covers all three seeds. These adapters are trained for this constrained readout.

## What accompanies the adapters?

Use [the earlier weights](https://huggingface.co/nicktitterton/nanollm/tree/pair-designers) as controls. This release contains only the new weights, plus both sets of saved predictions. In `logits`, `scores.safetensors` contains the original prompt and `alternate.safetensors` contains the prompt with the extra line. The base and both sets of twelve players appear in each file. [Choices](choices.json) binds each score digest to a request order. The CPU reader and the full two-model replay are documented in the [guide](https://github.com/NTitterton/atompile/blob/main/docs/feedback-tables.md).

## Limits

All results use a stationary contact model of one gear family derived from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts). Test bands overlap and the 1,024 training cases are shared with Pair Trial. A lower error here does not establish better power transmission in motion, strength, thermal stability or transfer to other machines. Use fresh geometries to test generalization.
