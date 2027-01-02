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
# nanoLLM · Brake Players

**Work in progress.** A designer chooses two cuts on a 16-tooth carbon gear. An inspector chooses an opening where using a better pair of cuts might help. Both roles see the incomplete drawing and act independently. The goal combines surviving five brake settings with delivering uniform work.

[How to run](https://github.com/NTitterton/atompile/blob/main/docs/brake-players.md#ask-the-players-about-a-wheel) · [Example](example.json) · [Architecture](architecture.json) · [Rules](rules-brake-players.json) · [Five Brakes data](https://huggingface.co/datasets/nicktitterton/atompile/tree/five-brakes)

On 480 unseen drawings with the original option order, self-play kept **34,837 of 61,440 starts** working at all five loads in the 20 fs screen. That is 103 more than supervision. Mean credit was 0.339223 for self-play, 0.339211 with a fixed opponent and 0.337561 after supervision. A local rule using triples of teeth led with 0.341050. The [registered comparison](https://github.com/NTitterton/atompile/blob/main/docs/brake-players.md#did-the-players-improve-on-new-wheels) resamples complete drawings within pairs of editable sites.

**The order of the options matters.** [Reversing only the cuts](https://github.com/NTitterton/atompile/blob/main/docs/marker-order.md#does-it-follow-the-cut) changed 477 of the 480 physical answers and cost self-play 403 successful starts in that same screen. Use the exact prompt and grouping for reproduction.

On those same choices, requiring all five loads at [both finer simulation steps](https://github.com/NTitterton/atompile/blob/main/docs/fine-cuts.md#does-the-advantage-survive) reduced the self-play lead over supervision from 103 successful starts to nine. The paired 95% interval for the difference in work credit then included zero.

In a [separate design test](https://github.com/NTitterton/atompile/blob/main/docs/five-brake-design.md#did-either-finalist-beat-uniform) with direct contacts, the designer's first proposal kept 73 of 128 starts working at both finer settings. A search through the measured cuts kept 80. The unmodified reference kept 81. Both proposed wheels delivered slightly less uniform work per input on shared starts.

## Ask about a drawing

Run from a checkout of the [project](https://github.com/NTitterton/atompile) with its dependencies installed.

```sh
export PYTHONPATH=src
python scripts/download_experiments.py brake-players
tool=scripts/workshop/try_brakes.py
python "$tool" --split test --index 0
python "$tool" --policy supervised --split repeat --index 119
python "$tool" --live --checkpoints "$CHECKPOINTS" --drawing X00Y002311200000
```

The first two calls to the reader retrieve saved model outputs on CPU. The last runs GPT-OSS-120B on a GPU with the requested drawing. Use the project checkpoint directory. The expected base revision is `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. A fresh drawing takes exactly 16 characters with an X before a Y and the other 14 digits drawn from 0 through 3.

## What the weights do

This release contains 18 rank-16 LoRA adapters. Each has 331,776 trainable parameters on the final block's attention projections. The directory layout is `role/stage/seed`. Use one of `designer` or `inspector`, one of `supervised`, `fixed` or `league` and a seed from 27010171 through 27010173.

For each seed the two players first train on 1,920 drawings with all 16 × 16 payoff entries. Two continuations start from those same supervised weights. One freezes the opponent. The self-play branch updates both players against each other. The primary comparison uses the same 480 new drawings for all players. A separate 120-question panel reuses a repeating wheel. Keep these scores separate.

The inference code scores the next digit at 16 markers in a teacher-forced prompt. For each adapter, take the logit for 1 minus the logit for 0 and subtract that same margin for the base model using an identical prompt and batch. Apply softmax over the 16 corrected margins. Average the three unrounded policies for each role, round each probability to the nearest trillionth with ties to even and choose the earliest maximum. The unmodified model uses its raw margins and provides a designer only.

This is a constrained choice experiment. Its action order, motor schedule and geometry come from one family of carbon gears. A custom choice has no measured outcome in this interface. Simulated rigid motion under five viscous brakes cannot establish real-world strength, lifetime or manufacturability.

## Credits

[OpenAI GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) is the base model. The new adapters are Apache 2.0. The accompanying original examples and measurements are CC BY 4.0 with attribution to Nick Titterton, AtomPile. The starting geometry derives from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Its [MIT notice](Diamond_Machine_Parts.LICENSE) is included. See [the project credits](https://github.com/NTitterton/atompile/blob/main/README.md) for the upstream sources.
