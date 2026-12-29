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
# nanoLLM · Rebuild a gear pair after one attempt

Twelve GPT-OSS-120B adapters for a small design game. The input describes a rigid S8–H16 gear pair, errors in shaft positions, operating conditions, six proposed changes and the outcome of eight starts on the draft. The designer suggests one alternative. In self-play a separate opponent tries to predict which start will fail after installation.

[Measured games](https://huggingface.co/datasets/nicktitterton/atompile/tree/rebuild) · [Source and commands](https://github.com/NTitterton/atompile/blob/main/docs/rebuild.md#how-to-run-the-trained-player) · [First eligible example](example.json) · [Scores](choices.json) · [Results](results.json)

## What changed?

Across 384 test installations at 5 fs, the unmodified draft scored 0.40674. Self-play with one retry scored 0.43793 and supervised learning scored 0.43490. The paired self-play gain over supervision was +0.00304, with a 90% bootstrap interval from −0.00152 to +0.00803. A rule using nearby training installations scored 0.45703. It passed all eight starts on 61 of 384 sites, compared with 47, 50 and 48 sites for the three self-play seeds. Self-play trailed supervision on the smaller sets run at a finer time step and for three times as long. These are rigid-rotor simulations in one family of gear pairs.

We froze the [trained weights](https://github.com/NTitterton/atompile/blob/0d5d85b9d5167b71f4bdc7c63083afa2d91e10ef/reports/rebuild-fit.json) before measuring the 384 new drafts, the [proposals](https://github.com/NTitterton/atompile/blob/f9abd70193ecf7065503ac97b96fb89fc72056e6/reports/rebuild-choices.json) before trying the alternatives and the [installed machines](https://github.com/NTitterton/atompile/blob/54ee16b387cfad2ef3cf14cfbdb9ea24f6ec13a4/reports/rebuild-final.json) before grading them at 5 fs. Each installation contributes one paired difference averaged across three initialization seeds. The 90% bootstrap intervals describe variation across installations with the fitted players held fixed. The first 32 were checked again at 1.25 fs. The first 48 were checked over triple the travel at 5 fs.

## Select the right adapter

| Folder | Role |
| --- | --- |
| Root | Designer trained against the learning tester, first seed 2731503 |
| `tester/` | Opponent of that designer |
| `supervised/` | Designer trained on the best average score, sharing credit on ties |
| `direct/` | Same supervised starting point, then reward training against a uniform tester |
| `2731504/` and `2731505/` | The four roles for each other seed, with the self-play designer in `league/` |

The root seed was fixed in advance. Use **one adapter at a time** with [the pinned base](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). Follow [the prompt and word indices](architecture.json) and [the player implementation](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/rebuild_player.py). Take the first highest logit over A–F for a designer. For a tester, subtract each digit's base logit from that digit's adapted logit in float32 before taking the first maximum. The score ranks legal actions within a role.

Use a [source checkout](https://github.com/NTitterton/atompile). The first two commands recover an installed machine and its results without loading weights. The second needs a C11 compiler. The third retrieves the checked bundle. The final command also needs the training environment, the [base revision](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a), and a suitable GPU.

```sh
atompile rebuild --download --site 0 --policy league --request installed.json
nanollm drives runs/grade --request installed.json

python scripts/download_experiments.py rebuild-players
nanollm rebuild runs/repair --demo --policy league --seed 2731503 \
  --weights artifacts/experiments/rebuild-players --checkpoints .local/checkpoints
```

Use the physical `--input` format in [the live example](https://github.com/NTitterton/atompile/blob/main/docs/rebuild.md#try-the-repair-on-another-installation) to replace `--demo`. The local simulator measures the draft at 20 fs. If it fails any start, test the proposed assembly under the same eight conditions. The proposal replaces the draft only if the new score is strictly higher. A tester action never gives a designer another attempt. The benchmark also records predictions for drafts that need no retry.

## Training and inference

The 1,408 training installations use measured games with every counterfactual. A designer earns half for passing its opponent's start and half for passing all eight with the retained machine. The tester receives the negative. Supervision splits probability evenly across the best actions. For each seed, four supervised passes over informative examples precede two independent six-pass runs from that same fit. One run maximizes exact expected reward against a uniform tester. The other updates the designer and the opponent simultaneously, holding each fixed in the other's loss. See [the optimizer](shims.json), [protocol](settings.json) and [training report](training.json).

Each adapter has **331,776 learned parameters**. Rank-16 LoRA affects the query, key, value and output projections of block 36. The MXFP4 base and vocabulary stay frozen. The first 35 blocks see one request at a time, right-padded to width 384. Training uses batches of 16 in the last block. Deployment uses one request throughout. The [replay](https://github.com/NTitterton/atompile/blob/main/docs/rebuild.md#how-to-run-the-trained-player) checks every raw logit against the original stack. Different packing, software or hardware can change the selected token.

The machine menu, installation errors and load range are specific to this game. The players choose among existing alternatives. They do not generate arbitrary coordinates or demonstrate that a device can be built. Use the linked dataset for source notices and the limitations of the rigid-body simulations.
