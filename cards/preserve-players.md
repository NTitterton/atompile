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
# nanoLLM · Preserve Players

**Work in progress.** Each designer reads the original gear’s starting conditions and chooses one of 48 equal-mass edits. To win, gain at least one working start and lose none. The learned tester chooses one of eight operating conditions and looks for losses there.

[Run the model](https://github.com/NTitterton/atompile/blob/main/docs/protected-starts.md#try-the-preserve-designer) · [Example](example.json) · [Rules](settings.json) · [Results](results.json) · [Preserve Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/preserve-repairs)

## What the comparison showed

Over 2,048 new drafts on the 20 fs screen, the combined estimate won 185 times and the frozen GPT-OSS-120B model won 57. The supervised correction made 178 successful repairs. Self-play gave 152, training with a uniform tester gave 151 and keeping the challenge fixed at condition 5 gave 150. With explicit wording, the self-play ensemble gained 21 wins and lost another 21.

Requiring no loss at either 5 or 1.25 fs and the same new success at both gave **52 wins for self-play and 57 for the combined estimate**. Thirteen of the original 152 self-play wins met this test. Thirty-nine other edits newly qualified. Direct contact calculations on the first two drafts gave zero wins to all four tested methods at either step. On one proposal the 5 fs estimate showed seven gains and no losses. Direct contact gave five gains and two losses.

## Run one decision

This is a collection of fifteen rank-16 LoRA adapters for [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b). Use one adapter at a time on the [pinned revision](architecture.json). There are three seeds. Each has a supervised designer, three designer continuations and a learned tester. The earlier [Centered Players](https://huggingface.co/nicktitterton/nanollm/tree/centered-players) used for comparison are distributed separately.

1. Supply a 16-digit drawing and the 128 pass flags. The [decoder](https://github.com/NTitterton/atompile/blob/main/src/atompile/preserve_designer.py) maps the 48 actions to physical tooth changes.
2. Estimate gains and losses with the [transition counts](transitions.json) and the [local model](prior.json). The score favors a high estimated chance of recovering a start while preserving every pass.
3. Subtract the frozen action logits, center the difference across the 48 options and take its hyperbolic tangent. Add twice the combined prior. The default ensemble averages log probabilities across the three self-play designers.
4. Simulate the proposed change and compare launch identities. Keep the draft if a pass is broken or no new pass is added.

The saved scores support CPU replay. Repeating inference requires the base model and the project’s training environment. Ordinary text generation does not apply the physical prior or constrain the action. The simulations cover a single family of rigid carbon and hydrogen gears under a nominal 925 pN nm brake. A successful repair establishes neither durability nor fabrication feasibility.

New adapters © 2026 Nick Titterton, Apache 2.0. The base model and original data retain their terms.
