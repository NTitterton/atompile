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
# nanoLLM · Repair under a steady torque

This specialized GPT-OSS-120B adapter reads four simulated starts of a rigid S8–H16 hydrocarbon gear pair. It suggests **one edit**. Both shafts can accelerate. The motor supplies a constant input torque and the follower drives a viscous load. Look at the [first example](example.json) for a complete prompt, answer and trajectories.

The adapter has 851,776 trainable parameters, starting from the [supervised repair weights](https://huggingface.co/nicktitterton/nanollm/tree/repair/imitation). Its 24 rounds of [self-play](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md) use 5,760 launches. Each round updates the attention and output factors of the designer and the policy of a competing installation tester. The exported policy is the last update. The adapter includes all changes from the base. Load it alone on the [pinned GPT-OSS release](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a).

## How well did the last update work?

Each adapter made one greedy proposal from the same four simulated starts for each of 96 new installations. The six familiar opening designs occurred 16 times each. We [published the answers](https://github.com/NTitterton/atompile/blob/5b1d166db3dc0023cc7aad41aac6e5213668366a/reports/motor-edits.json) before running the fine tests. No retries or filtering.

| Editor | Mean score | Starts passed out of 384 | All four starts passed out of 96 |
| --- | ---: | ---: | ---: |
| Leave unchanged | 0.1184 | 84 | 4 |
| Supervised | 0.2062 | 154 | 5 |
| Trained at prescribed speed | 0.2308 | 171 | 6 |
| This adapter | 0.2454 | 179 | 7 |

For each passing start, credit is brake work relative to the ideal at target speed, capped at one. Failures get zero. The score averages the mean and lowest of the four credits. The improvement over supervision was +0.0393 with a paired 90% interval of +0.0151 to +0.0643. The improvement over the fixed-speed editor was +0.0146 [−0.0114, +0.0399]. On 138 starts that both the supervised and motor editors passed, brake work differed by less than 0.2 eV in about 4,806 eV.

**Important limitations.** The 000 / 060 opening supplied about 78% of the net gain over supervision. On 028 / 059, mean score fell from 0.1599 to 0.1057. [See all six results](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md#was-the-improvement-spread-over-the-six-openings). The first field was **005 on every request**. This matches the most frequent diagnosis on 62 of 96 requests without distinguishing any of the other faults. Use the simulator to diagnose and verify every proposal. The model left the driver intact in all 96 proposals and chose follower cut 059 in 95. Nothing here establishes performance on another gear family.

In an [exploratory check](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md#did-the-editor-match-repairs-to-installations), a fixed edit using cuts 000 / 059 at the original shaft positions passed 173 starts and all four on six installations. Motor's score advantage was +0.0121, with a paired 90% interval of −0.0133 to +0.0373. Giving the same edits to different installations with the same starting design matched or beat Motor in 873 of 8,192 shuffles. The results leave the value of matching a specific repair to the installation uncertain.

## What to do with six numbers

Use the chat template and six separate token masks from [the architecture file](architecture.json). Each field has exactly three digits. The first is a fault code. Code 007 includes failures in **average speed and late speed** as well as the gear ratio. The next two fields are complete cut IDs. The remaining fields specify increments to the shaft spacing, axial offset and tooth register. The diagnosis never changes the physical test. The two input directions and two starting speeds always use the same installation.

[Training history](league.json) · [All committed edits](selection.json) · [Measured outcomes](results.json) · [Motor League dataset](https://huggingface.co/datasets/nicktitterton/atompile/tree/motor-league)

## Check a decision on CPU

Run these commands in the [source checkout](https://github.com/NTitterton/atompile) with the training and Hub extras. The first replay compares the conditioning measurements, greedy edit, geometry, contacts at the retained states and scores without loading base model weights. The observation command simulates a new prompt using an example brief.

```sh
python scripts/download_experiments.py motor-repair
sh scripts/build-contacts.sh
python scripts/workshop/motor_editor.py --replay artifacts/experiments/motor-repair/example.json
python scripts/workshop/motor_editor.py --observe --request examples/briefs/repair.json
```

## Request a new repair

Use the [inference instructions](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md#ask-for-a-repair-under-steady-torque) with a local GPU checkpoint. Either use the expanded PEFT weights or load the compact factors in `compact/motor.safetensors`. Measure the resulting geometry. The model can still reduce reliability or leave a machine unchanged. The reported work fractions are mechanical measurements in one rigid simulation and leave out material damping, bearings and electrical losses. A pass does not demonstrate manufacturing feasibility or operational safety.
