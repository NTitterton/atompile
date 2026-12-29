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
# nanoLLM · Choose a mounting and challenge it

This branch contains **twelve GPT-OSS-120B LoRA adapters**. Given the same mounting conditions, one policy picks a letter A–F and another predicts a difficult start 0–7. The designer must keep that mounting for all eight starts. Both policies use the same frozen base. Each has its own weights.

[First recorded decision](example.json) · [Source and protocol](https://github.com/NTitterton/atompile/blob/main/docs/shims.md) · [Measured games](https://huggingface.co/datasets/nicktitterton/atompile/tree/shims) · [All decisions](choices.json) · [Results](results.json)

## What was measured?

On **256 unseen installations** the self-play designer scored **0.41089** and the supervised designer scored **0.42285**. The paired difference was −0.01196, with a 90% interval from −0.02124 to −0.00326. Each site has equal weight after averaging over all three seeds.

| Policy | Mean score | Installations passing all eight starts |
| --- | ---: | ---: |
| Supervision, uniform-tester training or always E | 0.42285 | 23 |
| Self-play | 0.41089 | 21, 22 and 20 |
| 32 nearest training installations | 0.42969 | 27 |
| Best fixed mounting in training, A | 0.37744 | 18 |
| Best action at each site given all outcomes | 0.51733 | 58 |

Supervision and training with a uniform tester chose the same correction E at every site. Self-play changed that decision at 96 sites in at least one seed. Its tester put the highest weight on reverse from rest under torque everywhere. These policies have the same six physical options. The hindsight row needs the outcomes of all six. The lookup rule uses only training scores.

The lookup advantage over always E is uncertain. The paired difference on the 256 sites was +0.00684, with a 90% interval from −0.01172 to +0.02588. The [energy and repeat checks](https://github.com/NTitterton/atompile/blob/main/docs/shims.md) distinguish a change in the measured motion from a change in the tested sites.

The comparison uses three fitted seeds and 256 new installations. The [choices](https://github.com/NTitterton/atompile/commit/6ebec764f04e1f30d4a1d56952169ac629a43827) were public before the simulations. We average the three paired differences at each installation before bootstrapping installations. The 90% interval describes variation over installations with these fitted weights held fixed. The first 32 settings repeat at half the step limit. The first 48 repeat for three times the duration. All repeats keep the original choices.

## Select the right adapter

| Folder | Role |
| --- | --- |
| Root | Designer trained against the learning tester, first seed 2731503 |
| `tester/` | Opponent of that designer |
| `supervised/` | Designer trained on the best average score, sharing credit on ties |
| `direct/` | Same supervised starting point, then reward training against a uniform tester |
| `2731504/` and `2731505/` | The four roles for each other seed, with the self-play designer in `league/` |

The root seed was fixed in advance. Use **one adapter at a time** with [the pinned base](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). Follow [the prompt and word indices](architecture.json) and [the player implementation](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/shim_player.py). Take the first highest logit over A–F for a designer. For a tester, subtract each digit's base logit from that digit's adapted logit in float32 before taking the first maximum. The logits express preferences among these moves. They do not estimate how often the machine will work.

In a [source checkout](https://github.com/NTitterton/atompile) with the training dependencies, the first command retrieves the checked bundle. The second exports a recorded choice without loading the full model. The third runs its eight starts with a C11 compiler.

```sh
python scripts/download_experiments.py shim-players
python scripts/workshop/select_shim.py artifacts/recorded --recorded 0
nanollm drives runs/first --request artifacts/recorded/request.json
```

For a new installation use `--demo` or `--request` with the pinned GPU checkpoint. Use `--policy` and `--seed` to change the designer. [The full replay](https://github.com/NTitterton/atompile/blob/main/docs/shims.md#repeat-every-prediction-from-the-base-model) checks the exact numerical stack and batch dimensions. A one-prompt call can round differently.

## How the players learned

The MXFP4 base and vocabulary stayed fixed. Each adapter has **331,776 trainable parameters** in the final decoder block, with rank 16 and scale factor 2 on the query, key, value and output projections. The [fit](training.json) used the full matrix of six actions by eight starts at each of 1,536 installations. The first 35 blocks saw the prompts without labels. Their cached states were reused during training.

Supervision used four passes over games with unequal scores. We then forked each designer into two copies. Each received six passes over all games in the same order. The self-play copy and a separate tester learned simultaneously from exact expected rewards against one another. The control used a uniform distribution over starts. The objective keeps the designer close to supervision and the learning tester close to uniform. [The study plan](settings.json) gives the penalties and optimizer settings.

The training labels come from a coarser timestep than the test. The six actions assume exact prior measurement of installation errors and share the same rigid carbon rotors. These adapters cannot create an arbitrary molecular structure or establish reliability in hardware.
