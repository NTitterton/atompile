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
# nanoLLM · Bridge Players

**Work in progress.** Each design removes six paths from a carbon gear and restores two support paths. The designer ranks new combinations of these changes. The challenger predicts which way to load the wheel to bring it closest to a twist limit.

[How to run](https://github.com/NTitterton/atompile/blob/main/docs/two-bridges.md#use-the-bridge-players) · [Example decision](example.json) · [Model details](architecture.json) · [Game](rules-bridge-game.json) · [Bridge Search data](https://huggingface.co/datasets/nicktitterton/atompile/tree/bridge-search)

## Can a second bridge support a lighter wheel?

The self-play and fixed-opponent designers picked the best estimated repair on 728 of 768 menus. Supervised training found 729 and ridge regression found 736. All three trained ensembles chose the same 121,998.151 Da pair for their first proposal. It passed five of eight force tests and recovered after six. The wheel shared by the two eight-solve searches passed four of eight tests at that mass and returned after all eight. The 13 distinct force nominees included no complete pass.

## Try a different design

Use the current [project checkout](https://github.com/NTitterton/atompile) to rank one to 128 compatible programs with the same net carbon saving. This example uses a CPU and the stored readouts.

```sh
export PYTHONPATH=src
python scripts/download_experiments.py bridge-players
tool=scripts/workshop/try_bridges.py
python "$tool" --print-menu 24 > menu.json
python "$tool" --request menu.json
python "$tool" --request menu.json --policy fixed
```

The weights are 18 rank-16 PEFT adapters with 331,776 trainable parameters apiece. Each of three seeds has a supervised designer and challenger. Both roles then train against their frozen supervised opponent or against each other. Load one adapter at a time, for example `design/league/828031`. The original base checkpoint is required for fresh inference. Use the exact [revision and marker layout](architecture.json).

* Each model sees two local edits at a time. Score A versus B for the designer and digits 0 to 3 for the challenger. The last attention block has learned updates to the query, key, value and output projections.
* For the trained players subtract the base scores, apply the bounded correction and combine the predictions over 27 interactions. The interaction between the two restored paths only contributes through the mechanical model.
* The smallest estimated twist margin and four directional margins provide the starting scores for picking a design and a load. Larger design scores rank higher. Neither score is a probability. Ties go to the lexicographically first program and the first axis.

Training uses the earlier collection of five cuts and **one** restored bridge, including its test split. Search uses six cuts and **two** restorations on the same parent. The transfer test concerns new combinations. Individual edits and many interactions are shared. Ranking a program leaves its caps, balance, stiffness, behavior under contact and unloaded return to be checked. A passing static simulation alone cannot establish reliable motion or fabrication.

## Credits

[OpenAI GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) is the base model. The new adapters are Apache 2.0. The accompanying original examples and measurements are CC BY 4.0 with attribution to Nick Titterton, AtomPile. The starting geometry derives from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Its [MIT notice](Diamond_Machine_Parts.LICENSE) is included. See [the project credits](https://github.com/NTitterton/atompile/blob/main/README.md) for the upstream sources.
