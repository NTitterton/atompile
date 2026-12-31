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
# nanoLLM · Best Reply

Choose one pair of tooth cuts to test after seeing 49 measurements. Each of the twelve GPT-OSS-120B adapters considers all 432 options. The plain view gives the original measurements. The informed view also summarizes which two loads had the highest costs on the best drawing already known.

[Run a designer](https://github.com/NTitterton/atompile/blob/main/docs/best-reply.md#try-a-best-reply-designer) · [Trials](https://huggingface.co/datasets/nicktitterton/atompile/tree/load-feedback) · [Example](example.json) · [Results](results.json)

**Public practice release, work in progress.** On 960 installation requests, the best-reply designer reduced the worst squared torque error by 83.500 (pN nm)² on average with the original prompt. A learned opponent gave 83.037 and a uniform one gave 84.377. The advantage over the learned opponent reversed at the larger offset. All three methods got to reject unsuccessful proposals. These are static model comparisons on shared practice cases.

## Find the weights

The root holds the informed reply adapter for seed 2731503. [Architecture](architecture.json) maps every other variant to a folder. Each adapter changes 331,776 parameters in the four attention projections of the last decoder block. This is a restricted action readout. Free text generation has no score here.

- `reply` computes the optimal regularized opponent distribution on eight signed loads for each training request. Hold it fixed during each gradient update.
- `floor` trains on the reduction in the largest of the eight costs. It drops the additional reward at an opponent-selected load.

Both start at the same supervised weights for the corresponding prompt and seed. For reference see [Pair Designers](https://huggingface.co/nicktitterton/nanollm/tree/pair-designers) and [Feedback Designers](https://huggingface.co/nicktitterton/nanollm/tree/feedback-designers). Six epochs per branch, two presentations and three seeds give 4,608 updates. Neither branch requires a tester at inference.

## Reproduce a move

Use [the provided player](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/reply_designer.py) to reproduce decisions. Use the same tokenizer, right padding to 400 tokens, markers and reference scores in the identical batch. At each of sixteen start positions read the logits of codes 10–36. Subtract the frozen scores in float32, add the physical prior in float64 and choose among all 432 alternatives together. Break ties on the predicted peak error, total error and drawing index.

The `logits` directory includes the base, supervised and new adapter predictions on the two matching prompts, plus the training traces. The [sealed moves](choices.json) bind every request to those scores. Check the chosen trial on all eight loads and keep the original drawing when the trial fails to reduce the peak cost. Compare mean reductions including zeros.

## Limits

The same 1,024 training cases and 960 evaluation requests appear in the Load Feedback comparison. The scoring rule and cases were fixed before revealing the results. We developed these objectives after inspecting training behavior. The requests reuse placements, tooth registers and load ranges. This stationary simulation of a single gear family from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts) cannot establish power delivery in motion, structural stability or transfer to unfamiliar machines.
