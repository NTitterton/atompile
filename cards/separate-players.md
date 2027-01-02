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
# nanoLLM · Separate Players

**Work in progress.** Does the number of earlier choices affect a designer’s answer? Here the same GPT-OSS-120B reads one gear drawing and sixteen independent continuations. Each continuation describes a possible edit and an opening for a brake test. Both players train on 1,920 of these drawings.

[Study and commands](https://github.com/NTitterton/atompile/blob/main/docs/separate-cuts.md#try-the-separate-players) · [Example](example.json) · [Architecture](architecture.json) · [Protocol](rules-separate-cuts.json) · [Cut Permutations](https://huggingface.co/datasets/nicktitterton/atompile/tree/cut-permutations)

On 480 shuffled test drawings the self-play designer gained 0.002263 mean credit and 158 passing starts over a self-play designer with ordinary attention and the same shuffling. The paired interval over drawings was +0.000407 to +0.004123. The independent fixed-opponent designer finished six starts higher and the local rule led by 70. Reversing intact choices changed 150 of the independent self-play answers. This comparison uses a rigid 20 fs screen at five loads.

## Compare a drawing in three orders

With the [repository](https://github.com/NTitterton/atompile) and its Python dependencies installed, run the following on CPU.

```sh
export PYTHONPATH=src
python scripts/download_experiments.py separate-players
tool=scripts/workshop/try_separate_players.py
python "$tool" --index 479 --view shuffled
python "$tool" --index 479 --view reversed
python "$tool" --index 479 --view mirrored
```

Compare `physical` and `physical_probabilities`. Reversing intact markers moves the cut and the opening together. Mirroring only the cuts changes their pairing with openings. Use `--role inspector` to choose a brake opening. Add `--live --checkpoints "$CHECKPOINTS"` to run the model on the original stack. For a new drawing in live mode, replace the index with `--drawing X00Y002311200000`.

## Use the independent attention mask

The 18 PEFT directories follow `role/stage/seed`. Choose designer or inspector, supervised, fixed or league, and one of 27010171, 27010172 and 27010173. For example `designer/league/27010171` contains a designer trained against changing opponents.

Use the [reference implementation](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/separate_cuts.py) for all 36 layers. A standard causal mask over the packed input would let one marker see the previous choices. Each 11-token marker must see only its own causal history and the shared 200-token prefix. Reset the logical positions to 200 through 210 for every marker. Apply the sliding attention window at logical distances.

Subtract the base model’s logit margin for digits 1 versus 0 from each trained margin, normalize over the 16 markers and average the three seed distributions. Round to trillionths. The first maximum in display order wins. Map this to a physical cut or opening. Exact ties can change the winning option when the order changes.

These are constrained decisions on one family of carbon gears. No individual logit represents a probability of passing. New proposals require independent physics checks. The simulations use short rigid trajectories and cannot establish chemical stability, durability or manufacturability.

## Credits

[OpenAI GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) is the base model. The new adapters are Apache 2.0. The accompanying original examples and measurements are CC BY 4.0 with attribution to Nick Titterton, AtomPile. The starting geometry derives from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Its [MIT notice](Diamond_Machine_Parts.LICENSE) is included. See [the project credits](https://github.com/NTitterton/atompile/blob/main/README.md) for the upstream sources.
