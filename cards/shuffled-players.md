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
# nanoLLM · Shuffled Players

**Work in progress.** Does an edited gear keep working when the choices appear in different positions? This comparison uses the same 1,920 practice games, checkpoint and update schedule to train two groups of designers and inspectors. One sees the original list. The other sees a new arrangement of cuts and openings for each drawing.

[Study and commands](https://github.com/NTitterton/atompile/blob/main/docs/shuffled-cuts.md#try-the-shuffled-players) · [Example](example.json) · [Architecture](architecture.json) · [Protocol](rules-shuffled-cuts.json) · [Cut Permutations](https://huggingface.co/datasets/nicktitterton/atompile/tree/cut-permutations)

The self-play designer trained with shuffling scored 0.336005 on 480 shuffled test questions, compared with 0.335171 after training with ordered lists. The paired 95% interval for the difference crossed zero. When the shuffled cuts were mirrored, the two teams kept the same physical edit on 71 and five drawings respectively. The local three-tooth rule scored 0.339387.

## Read a saved choice

From a checkout of the [project](https://github.com/NTitterton/atompile) with the Python dependencies installed, fetch this branch and compare both training methods.

```sh
export PYTHONPATH=src
python scripts/download_experiments.py shuffled-players
tool=scripts/workshop/try_shuffled_players.py
python "$tool" --policy original-league --index 479 --view shuffled
python "$tool" --policy mixed-league --index 479 --view shuffled
python "$tool" --policy mixed-league --index 479 --view mirrored
```

This stored path uses the digit scores of the requested policy. Add `--role inspector` to choose an opening. Add `--live --checkpoints "$CHECKPOINTS"` on the training stack to run the policy. To make a new proposal, use `--drawing X00Y002311200000` instead of an index in live mode. The tool uses the same marker orders as row zero for new inputs.

## Which model files?

There are 18 new projections and the 18 corresponding [original projections](https://huggingface.co/nicktitterton/nanollm/tree/brake-players). Four path components identify each PEFT folder. For instance `designer/league/27010171/mixed` is one designer trained with shuffled markers and a changing opponent.

* Choose a role, `designer` or `inspector`.
* Choose the training stage, `supervised`, `fixed` opponent or `league` self-play.
* Choose the seed, 27010171, 27010172 or 27010173.
* Choose the training list, `mixed` for shuffled training or `original` for fixed positions.

Both roles use the same prompt. Score the next digits 0 and 1 at every marker and subtract the unmodified model's logit margin. Normalize across all 16 markers. The ensemble averages the three distributions before rounding to trillionths and selecting the first maximum. Map that position to a physical cut for a designer or an opening for an inspector. In particular, `mirrored` reverses the cut half of the shuffled list while preserving each opening's position.

These are constrained decisions on one family of carbon gears. No individual logit represents a probability of passing. New proposals require independent physics checks. The simulations use short rigid trajectories and cannot establish chemical stability, durability or manufacturability.

## Credits

[OpenAI GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) is the base model. The new adapters are Apache 2.0. The accompanying original examples and measurements are CC BY 4.0 with attribution to Nick Titterton, AtomPile. The starting geometry derives from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Its [MIT notice](Diamond_Machine_Parts.LICENSE) is included. See [the project credits](https://github.com/NTitterton/atompile/blob/main/README.md) for the upstream sources.
