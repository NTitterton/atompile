# AtomBench · Event Prompts

**Work in progress.** Give a new model a gear and ask it to save a failing start, choose where to put carbon back, find a likely error in a load forecast or bid on the torque a wheel can carry. This edition holds **9,024 presentations across nine tasks**. Each row includes the exact prompt and response format. Test answers, proposed solutions and player scores are separate.

[How to run a model](https://github.com/NTitterton/atompile/tree/main/examples/benchmark#run-the-nine-additional-tasks) · [Question hashes](provenance/extension-questions.json) · [Table reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/event_prompts.py)

## Start with the four bids

```python
from datasets import load_dataset

rows = load_dataset(
    "nicktitterton/atompile", "questions",
    revision="event-prompts", split="torque_bid", streaming=True,
)
item = next(iter(rows))
print(item["prompt"])
print(item["response"], item["description"])
```

A bid earns its stated torque only if the wheel passes all eight signed tests there. Use 0 to abstain. Keep the original ID with the answer. Send the model one question at a time in the original order. Use a fresh context without feedback for each call. Tell the model the required reply format. Keep reference results away from the model until all predictions are committed.

## Choose a task

{{COUNTS}}

* **Torque** uses four wheels at seven load levels. Submit a bid, or give eight pass probabilities per wheel and level. The two scores are related.
* **Support** uses 160 wheels in 80 matched pairs. Choose one of four repairs, or name the weakest loading direction for every choice.
* **Sign** uses 196 wheels. Predict eight test outcomes, or weight the tests to find a forecaster’s largest error.
* **Preserve** and **Inspect** use single-tooth edits on 2,048 drafts per task. A repair has to gain a successful start and lose none. An inspector challenges each proposal on a previously successful start.

`event` names the CLI task, `position` gives the row number and `view` numbers the different presentations of one case. For Support the `unit` is a pair of wheels. For Torque it is a wheel, even when the load varies. Treat these as grouping IDs within a split. Keep all related views together. The same machine can appear across studies. The grader uses physical order and its original rule for missing, invalid or duplicated answers.

These are open research tasks. A graded example can become familiar to a model. Report prior exposure, the settings and each result separately. A spring estimate, a rigid start and an atomistic force test measure different things. None establishes how a fabricated gear would perform.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). The tasks describe modified tooth cuts and gear interiors and use measurements from the original drawings. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
