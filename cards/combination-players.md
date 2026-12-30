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
# nanoLLM · Choose all 16 cuts from 49 trials

Twenty-four GPT-OSS-120B adapters learn to combine local changes or choose a difficult load. A designer sees a draft gear and feedback on each isolated substitution. It answers for all sixteen teeth simultaneously. The tester sees the same prompt and chooses an opposing torque. No model sees the combined gear's measured cost before choosing.

[Study and controls](https://github.com/NTitterton/atompile/blob/main/docs/tooth-combinations.md) · [Use a designer](https://github.com/NTitterton/atompile/blob/main/docs/tooth-combinations.md#recover-one-designers-move) · [Torque tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-combinations) · [Direct example](example.json) · [Ranked example](ranked/example.json) · [Scores](results.json)

**Public practice release, work in progress.** All nine trained ranked designers reproduced the Independent rule on all 480 new requests. The primary difference in worst-load cost between ranked self-play and Independent was exactly zero. Unadapted GPT-OSS-120B answering with physical cut indices achieved 32,545.98 (pN nm)², the lowest average among submitted methods when pooling the three seeds per training method. One seed trained against a uniform opponent reached 32,506.10. The 32 installations are related, with 15 torque bands apiece. These measurements test static torque error within one family of gear drawings.

## Match the prompt to the weights

Use the first seed's physical self-play designer by default. The layout and seed at the root were selected before evaluating. For the second encoding prepend `ranked/` to the path in this table. Load one role at a time with the [pinned GPT-OSS-120B revision](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a).

| Policy | Seed 2731503 | Replace N by 2731504 or 2731505 |
| --- | --- | --- |
| Supervised designer | `supervised/` | `N/supervised/` |
| Reward against a uniform tester | `direct/` | `N/direct/` |
| Self-play designer | Root | `N/league/` |
| Self-play opponent | `tester/` | `N/tester/` |

Read the 17 markers in [architecture.json](architecture.json) or [ranked/architecture.json](ranked/architecture.json). Append them without answers. At each of the first sixteen, read the logits of 0 through 3. A physical answer is the cut ID. A ranked answer gives a position in order of increasing mean single-edit cost on that tooth. Translate **all logits** into physical order before taking the first maximum. At the last marker, subtract the base scores for the eight digits from the opponent's scores in float32. Take the first highest difference. See the [decoder](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/combination_player.py).

## Train and replay

Each adapter has 331,776 trained parameters. Rank-16 LoRA updates the query, key, value and output projections in transformer block 36. The first 35 blocks and vocabulary stay frozen. Both versions use the same 1,024 training requests, exact balanced targets and eight-load payoffs. Each seed starts with supervision. From that common fit the designer learns either against a uniform choice of load or in self-play against a second policy learning to impose the greatest error. Training scores are stored in physical order. Deployment scores use the named answer order. The prefix processes groups of four padded to 384 tokens, followed by batches of sixteen in the final block. Keep the batch and hardware fixed when checking reproducibility.

The [export and replay procedure](https://github.com/NTitterton/atompile/blob/main/docs/tooth-combinations.md#export-the-two-adapter-sets) checks both training records, both submissions per layout, physical decisions and the first example. The dataset includes test outcomes and all local torque panels. Only the summarized single-edit observations belong in a player's prompt. The 480 questions share a small family of rigid gears, comparisons at nearby loads are correlated, and a low static torque error does not establish dynamic efficiency.

[Source and credits](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-combinations/provenance) · [Training history](training.json) · [Ranked training](ranked/training.json)
