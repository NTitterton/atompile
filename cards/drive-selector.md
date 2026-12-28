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
# nanoLLM · Choose a machine for two drives

Which gear pair should you install if it has to work with both a speed controller and a steady torque source? This adapter reads one complete S8–H16 design and four or eight installations at a time. Use it to **rank two to six options**. Select the same machine for every installation in the group.

[Worked example](example.json) · [Training and deployment](https://github.com/NTitterton/atompile/blob/main/docs/drive-selector.md) · [Two Drives dataset](https://huggingface.co/datasets/nicktitterton/atompile/tree/two-drives) · [All decisions](choices.json) · [Measurements](results.json)

## How did it do?

We offered six validation winners to each policy on 48 groups of four new installations. [The decisions](https://github.com/NTitterton/atompile/commit/bb52bae5eb15f00f41d0009a2a06d0ea4afdd1d3) were public before the test. Each installation includes forward and reverse starts from rest and in motion with each drive. The score averages the all-eight indicator and the fraction of individual starts that passed.

**Self-play scored 0.3590 and supervision scored 0.3600.** The paired change was −0.0010 with a 90% bootstrap interval from −0.0130 to +0.0111. Self-play scored higher on 7 groups, tied on 33 and scored lower on 8. The test gives no clear evidence that an adaptive opponent helped this selector.

| Policy | Mean joint score | Installations passing all eight / 192 |
| --- | ---: | ---: |
| Base model | 0.3535 | 8 |
| Supervised | 0.3600 | 12 |
| Uniform tester during updates | 0.3649 | 12 |
| Self-play | 0.3590 | 11 |
| Same validation winner every time | 0.3617 | 12 |
| Best on each group in hindsight | 0.4414 | 31 |

The hindsight row uses unavailable test measurements to maximize the joint score in each group. Its score describes room for improvement. On the first 24 installations at 2.5 fs the self-play change was +0.0234. On the first 32 with travel tripled it was −0.0215. These small checks use different subsets of the test panel.

Neither policy trained in the game selected a cut S8 driver on any of the 48 groups. Both chose among four mountings of the same teeth. Their H16 follower uses mask 963. The training prompts had included three of the six complete test machines at different installations. The comparison measures one fitted model on one rigid gear family. It does not establish the ability to invent new cuts or predict the behavior of a flexible machine.

## Training

We used the original [GPT-OSS-120B revision](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) in MXFP4. Each adapter contains 331,776 trainable parameters in rank-16 LoRA updates to the query, key, value and output projections of decoder block 35, counting from zero. The vocabulary rows stay fixed.

The [fit](training.json) used 1,429 prompts on 382 menus. The outcomes come from 64,160 simulated starts on **36 distinct installation settings**. We trained for three supervised passes on informative menus, then made two copies. One received a uniform distribution over offered installations for five passes. In the other, an adaptive tester for each menu put more weight on difficult installations. Both copies trained on the same complete tables of 8,020 machine and installation pairs. The rewards are exact expectations over those finite tables, with a penalty for divergence from supervision.

## Use one adapter at a time

The root is the designer trained with an adaptive tester. `direct/` holds the uniform tester control. `supervised/` holds their common starting policy. Use the [template and vocabulary rows](architecture.json). Compute the Yes logit minus the No logit at the final prompt position for each option. Take the first maximum in the canonical order. These logits are ranking scores. They are not calibrated probabilities of success.

In a [source checkout](https://github.com/NTitterton/atompile) with the training dependencies, the first command retrieves the verified bundle. The next replays the first recorded decision on CPU. The third runs all eight starts at its first installation using a C compiler.

```sh
python scripts/download_experiments.py drive-selector
python scripts/workshop/select_machine.py artifacts/pick --recorded 0
nanollm drives artifacts/first-trial --request artifacts/pick/request-0.json
```

To score a fresh menu, install the RL extra and use the [GPU instructions](https://github.com/NTitterton/atompile/blob/main/docs/drive-selector.md#try-the-selector) with the pinned model. The example writes the menu in editable JSON.

```sh
python scripts/workshop/select_machine.py artifacts/live-pick --demo
python scripts/workshop/select_machine.py artifacts/live-direct \
    --menu artifacts/live-pick/menu.json --policy direct
```

Batch size and numerical precision matter. Recomputing every final-layer query instead of just the last one changed **five of 192 decisions** across the base model and three adapters. [The numerical check](https://github.com/NTitterton/atompile/blob/main/docs/drive-selector.md#why-did-five-choices-change) traced four of those changes to the expert assignments. Keep the committed choices when reproducing the comparison.
