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

# Gear placement after comparing teachers on complete cycles

This experimental adapter picks one placement code for a nanotube bearing or a pair of rigid gears. It works with [GPT-OSS-120B at the fitted revision](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). Its rank-64 output projection changes 1,026 vocabulary rows. The 249,984 trainable parameters were fitted from stored final prompt states of the frozen transformer. Use this adapter alone on the stated base.

## Training

We compared two proposed mountings for 1,414 training drives. Each candidate faced four simulated operating conditions for a complete gear engagement cycle. We assigned zero delivery to failed runs. The choice with higher average delivery became the teaching answer. On ties we kept the all-condition short teacher. This changed 479 answers among 8,563 supervised prompts. The subsequent self-play used the same short tests as the control. Its policies competed with current and previous versions of themselves. The [protocol](settings.json) and [training records](report.json) give the exact comparison.

The adapter here had the best validation score among the three fits with these new labels. The [selection](selection.json) picked seed 617 at the first league epoch. The earlier short-screen recipe had higher mean validation and remains a separate control. The main project's v1 attention adapter is still preferred for general placement.

## Performance and use

This checkpoint passed all short conditions on 503 of 512 bearings, 150 of 960 static gears and 88 of 960 moving gears. Running the three paired seeds showed a smaller change after self-play than the change in training label quality might suggest. The mean short placement score went from 0.43372 to 0.43660. These test pairs were examined in prior work.

Use [the example](example.json) to check a reader. Feed only `input_ids` to the model, compare the final logits at `allowed_token_ids` and choose the corresponding three-character string from `menu`. Preserve leading zeros. Code `141` on this request is legal and fails. All 75 placements fail at least one short test here. The reference fields are for scoring only.

[Replay](replay.json) checked the expanded PEFT output weights against the saved state predictions. Different inference kernels or quantization settings can change the logits. These are simulated tests on fixed menus. They do not establish safety, manufacturability or stability of a physical device. See the [file hashes](manifest.json). Keep this research package private pending license and publication review.
