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
# nanoLLM · Support Players

**Work in progress.** Two gears offer the same four repairs. Will a designer choose a different site when it sees where the wheel has been cut? Can a challenger find the direction where the repaired wheel is least likely to stay inside the twist limits?

[Run one decision](https://github.com/NTitterton/atompile/blob/main/docs/paired-supports.md#try-the-support-players) · [Example](example.json) · [Method](rules-paired-supports.json) · [Support Repairs dataset](https://huggingface.co/datasets/nicktitterton/atompile/tree/support-repairs)

## What happened on held-out wheels?

The three trained ensembles chose exactly the same repairs as the local gain rule on all 160 test drawings. They found the best estimated repair 113 times. Self-play and fixed-opponent challengers found the weakest diameter on 493 of 640 options. Supervised challengers found 458 and ridge regression found 535.

In a separate force-field test on all four options for four drawings, every design rule passed 14 of 32 signed tests. Trained challengers exposed a failure on all 16 options. A constant choice derived from training did as well. None of the wheels passed every direction.

## Run the players

Use the current [project checkout](https://github.com/NTitterton/atompile) and the pinned [base model revision and paths](architecture.json). A recorded decision is available on CPU after downloading the archive.

```sh
export PYTHONPATH=src
python scripts/download_experiments.py support-players
python scripts/workshop/try_supports.py --index 0
python scripts/workshop/try_supports.py --index 1
```

There are 18 rank-16 adapters, with 331,776 trainable parameters each. Each of three seeds has a supervised designer and challenger. From those weights we make two independent runs. In one, each player faces the other supervised player throughout. In self-play, both players update simultaneously on all the actions. Only the last block’s query, key, value and output projections are adapted. Load one subfolder at a time, such as `design/league/2731503`. All use the same unmodified base.

* Read five cut paths and four restorations on the same parent, with the original twists, mass and local energy terms. Five blanks elicit the scores for A through D and the four possible diameters for each repair.
* Subtract the base logits. Add `asinh(gain_ppm / 2000)` to the designer’s scores. Apply softmax separately at each blank. Restore physical order, then average probabilities across four rotations and three seeds. For the base comparison take only its raw logits before softmax.
* Try the chosen repair under both signed loads at each diameter. Report failures and preserve paired comparisons. Each probability is an action preference. It does not estimate the chance of working.

The 380 training wheels and 160 test wheels share an ancestor, the same driver and 28 of the restoration sites. Removal 15 appears only in the test split. The spring estimates omit flexible motion and contact. A gear still needs geometry, balance, force and motion checks. No spinning machine or fabricated mechanism has been validated by this test.

## Credits

[OpenAI GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) is the base model. The new adapters are Apache 2.0. The accompanying original examples and measurements are CC BY 4.0 with attribution to Nick Titterton, AtomPile. The starting geometry derives from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Its [MIT notice](Diamond_Machine_Parts.LICENSE) is included. See [the project credits](https://github.com/NTitterton/atompile/blob/main/README.md) for the upstream sources.
