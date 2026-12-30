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
# nanoLLM · Repair a single gear tooth

Keep the independent gear or make one change. This release has **24 GPT-OSS-120B LoRA adapters**. Each layout has three supervised designers, three further trained against uniform loads, three trained in self-play and three opposing load selectors. The 49 measured drawings in the prompt surround the original draft. The 49 answers surround a new drawing made by combining the individually best cuts.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/one-tooth.md) · [Run an example](https://github.com/NTitterton/atompile/blob/main/docs/repair-tables.md#run-one-designer) · [Training data](https://huggingface.co/datasets/nicktitterton/atompile/tree/one-tooth) · [Guided answer](example.json) · [Plain answer](plain/example.json) · [Scores](results.json)

**Public practice release, work in progress.** The guided self-play correction had lowered worst-load cost by 54.22 (pN nm)² relative to the additive estimate during training. One training installation accounted for about 94% of that saving. On 480 held-out requests it raised cost by 92.41 on average, winning 89, tying 39 and losing 352 paired comparisons. The additive estimate improved the unchanged gear 403 times. Guided self-play improved it 303 times after averaging the three seed costs on each request. The assigned 49 drawings and the 49 eligible answers had no overlap on any test request.

## Load a designer

The root is the guided self-play designer for the first seed. Prepend `plain/` to each path to use a player that began from equal scores for all actions. Load one adapter at a time with the [pinned GPT-OSS-120B revision](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a).

| Policy | Seed 2731503 | Replace N by 2731504 or 2731505 |
| --- | --- | --- |
| Supervised designer | `supervised/` | `N/supervised/` |
| Reward against a uniform tester | `direct/` | `N/direct/` |
| Self-play designer | Root | `N/league/` |
| Self-play opponent | `tester/` | `N/tester/` |

## Read the decision

Use the [ranked prompt](https://github.com/NTitterton/atompile/blob/main/src/atompile/tooth_combinations.py) and all 17 markers in [architecture.json](architecture.json). At each of the first 16 markers subtract the base model's scores of digits 0–3 from those of the adapted model in float32. Compute the differences between residuals for digits 1, 2 and 3 and that for digit 0 at the same tooth in float64. Flatten in tooth order, prefix a zero for keeping the gear and compare all 49 entries. In guided mode add the [physical prior](https://github.com/NTitterton/atompile/blob/main/src/atompile/one_tooth.py) first. The first maximum wins. Digit 0 names the lowest-mean-cost cut on that tooth. The tester picks the first maximum of the eight adapted minus base scores at marker 17.

Each adapter has 331,776 parameters. LoRA of rank 16 updates attention query, key, value and output projections in block 36. The first 35 blocks stay frozen. Four supervised epochs train on the best single revision by worst-load cost. Then each seed branches for six epochs against uniform loads or a learning tester. The learner computes the objective over all 392 pairs of actions. Input batches have four prefixes padded to 384 tokens and the last block takes sixteen examples at a time.

## Interpret the release

[Replay instructions](https://github.com/NTitterton/atompile/blob/main/docs/repair-tables.md#export-and-replay) cover both strategy layouts and the two identical sets of joint deployment scores. The two strategies share the test prompts and frozen base. All 480 test questions reuse conditions from Tooth Combinations. A low error on these static curves does not establish work transmission, efficiency or a stable moving mechanism.

[Source and credits](https://huggingface.co/datasets/nicktitterton/atompile/tree/one-tooth/provenance) · [Guided fit](training.json) · [Plain fit](plain/training.json)
