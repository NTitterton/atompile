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
# nanoLLM · Spend one simulation on two gear teeth

A joint policy selects one of **432** nearby pairs of changes. An opponent chooses one of eight signed loads. The gear with the lower worst error stays installed. The release includes twelve GPT-OSS-120B LoRA adapters with separate weights for each designer and tester.

[Run a designer](https://github.com/NTitterton/atompile/blob/main/docs/pair-tables.md#run-a-designer) · [Study](https://github.com/NTitterton/atompile/blob/main/docs/pair-trial.md) · [Games](https://huggingface.co/datasets/nicktitterton/atompile/tree/pair-trial) · [Example](example.json) · [Grades](results.json)

**Public practice release, work in progress.** With one extra trial on 480 test requests, self-play found an improvement 265 times on average over three training seeds. Adding the two single-edit effects found 240. Those gains were larger. Additive captured 80.8% of the available gain, self-play 77.4%, uniform training 77.7% and a lookup on the nearest training installation 65.7%. All methods could keep the prior design. These are worst squared torque errors on a rigid angular grid. The questions and contact measurements were public before this study.

## Use the joint decoder

For each of sixteen positions, read the scores of codes 10 through 36. Each code changes this tooth and another one, two or three steps forward. Read eight possible tester choices at the last marker. The markers and token IDs live in [the architecture](architecture.json). Use [the provided player](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/pair_designer.py).

1. Compute unmodified GPT-OSS scores on the same batch. Use the special tokens and right padding from the study.
2. For each role subtract the frozen scores in float32. Use separate adapters. Add the physical prior to the designer in float64. Normalize over all 432 trials jointly. Use the greatest score, breaking ties by the additive peak, sum and drawing number.
3. Measure the selected trial and compare to the best drawing guaranteed by the original 49 measurements. A rejected trial earns zero. The tester influences training reward. Reported performance always measures the largest cost across all eight loads.

The first self-play seed, 2731503, is at the root. The other roles have separate folders. Each player updates 331,776 parameters in four attention projections of the last decoder block. Four supervised epochs precede separate six-epoch branches against uniform and learned opponents. The [training report](training.json) covers all three seeds. These adapters are trained for this constrained readout.

## Limits

The [data](https://huggingface.co/datasets/nicktitterton/atompile/tree/pair-trial/provenance) come from a rigid stationary model of one family of gears derived from Tom Moore’s Diamond Machine Parts. Test cases share installations with earlier practice releases. Results do not establish motion, material strength, thermal stability or performance on new families.
