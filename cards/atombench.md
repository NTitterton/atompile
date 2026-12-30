# AtomBench 1.0

**Public questions for evaluating atomic machine design.** Give a model the `prompt` field alone. The four tables contain no keys, scores, model predictions or simulation answer tables. The scorer and the recorded participants are separate downloads.

[Offline scorer](https://github.com/NTitterton/atompile/blob/main/docs/atombench.md) · [Original protocols](https://github.com/NTitterton/atompile/blob/main/docs/atombench-transfer.md) · [File format](https://github.com/NTitterton/atompile/blob/main/docs/atombench-data.md)

{{COUNTS}}

There are **608 problems** across three tracks. The extra 288 prompts reorder the design choices in the practice track. Count those as a second presentation of the same requests. Do not use one answer to answer another.

| Split | What to decide | Response |
| --- | --- | --- |
| `original` | Choose for torque, mass, diameter, launch status, mounting, repair or material exchange | `answer` with one letter A–F |
| `rotated` | Answer the six design events again after reordering | `answer` with one letter A–F |
| `interiors` | Move a carbon chain inside a new gear body at constant mass | `move` with an integer from 0 to 19 |
| `launch` | Change one tooth after observing the 128 starts of a draft | `move` with an integer from 0 to 47 |

## Inspect a question

```python
from datasets import load_dataset

cases = load_dataset("nicktitterton/atompile", "questions", split="interiors",
                     revision="atombench", streaming=True)
q = next(iter(cases))
print(q["prompt"])
```

Send one prompt in a fresh context, without tools, extra examples, feedback or conversation history. Preserve file order. Write a separate JSON Lines file per split with the original `id` and the response field. Only a Forecast response may add `probability` for the probability of a pass. The grader counts invalid, missing and duplicated decisions. Record model version, settings, costs and any prior exposure.

## Interpreting results

These are open practice and regression tests. The two transfers were held back for the original experiments. The prompts and answers are now public. Overlapping shapes, multiple trials of one gear and reordered prompts are not independent machines. Report each event in its own units and include failure counts. Static flex, rigid motion and estimated launch scores are distinct simulations. No score establishes fabrication or sustained operation.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). The tasks describe modified tooth cuts and gear interiors and measured simulation outcomes. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
