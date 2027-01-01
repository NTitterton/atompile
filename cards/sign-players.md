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
# nanoLLM · Sign Players

**Work in progress.** Forecast which of eight static loads a carbon gear will pass. A second player estimates where the forecaster is most likely to be wrong. The inspector may focus on a different sign from the one least likely to pass.

[Run the example](https://github.com/NTitterton/atompile/blob/main/docs/eight-signs.md#try-the-sign-players) · [Balanced Cuts data](https://huggingface.co/datasets/nicktitterton/atompile/tree/balanced-cuts) · [Predictions](sign-predictions.json)

On 196 fresh wheels, the base GPT-OSS checkpoint scored 0.305063 mean squared error over 1,568 signed tests. The supervised ensemble scored 0.212987, fixed opponents 0.165241 and self-play 0.169032. Lower error is better. Logistic regression on the historical examples won at 0.116451. Against the self-play forecast, the self-play inspector found 0.232005 mean squared error. Always choosing the positive twist across sectors 3 and 7 found 0.395526. The inspector seeks higher error.

## Reading a forecast

Give the pair mass in millidaltons, the torque in pN nm and eight spring estimates in millionths of a degree. The ensemble uses four presentations of the same physical signs and three trained seeds. The returned order is `04+ 04- 15+ 15- 26+ 26- 37+ 37-`.

The test set covers 196 new wheels at 1,070 pN nm. The eight outcomes share one geometry. Adding the probabilities gives an expected pass count. Multiplying them would assume independence. These estimates cannot certify an actual wheel or predict continuous operation.

## Reuse the weights

The 18 LoRA adapters cover a forecaster and an inspector. For each role there are three seeds and three settings. `supervised` learns from historical examples. `fixed` trains with a fixed opponent. `league` trains through self-play. Each adapter has 331,776 parameters in the attention projections of block 35, with rank 16 and alpha 32.

Use the [project code](https://github.com/NTitterton/atompile) with a pinned copy of [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) for new inputs. The reader can replay the published cases on a CPU from stored scores. The model expects the project’s structured encoder and scoring functions. Standard chat decoding does not implement this task. The base checkpoint is separate.

[Training](./sign-fit.json) · [Example](./example.json)

New adapters © 2027 Nick Titterton, Apache 2.0. Accompanying original examples and measurements © Nick Titterton, CC BY 4.0. Source and base model terms apply. The gear designs derive from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Keep [the original notice](https://github.com/NTitterton/atompile/blob/main/third_party/Diamond_Machine_Parts.LICENSE) with derived drawings.
