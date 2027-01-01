# AtomBench · Event Results

**Work in progress.** These are the exact constrained replies to [9,024 public AtomBench prompts](https://huggingface.co/datasets/nicktitterton/atompile/tree/event-prompts). On each task you can compare two frozen checkpoints, nine individual GPT-OSS adapters and three votes over seeds. The nine tasks cover 63 distinct adapters. The two torque tasks reuse the same forecasters as the signed load task.

[Comparison protocol](https://github.com/NTitterton/atompile/blob/main/docs/direct-events.md) · [Reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/event_results.py) · [Full score report](provenance/direct-events.json)

In 2,048 Inspect Design drafts, frozen GPT-OSS earned 71 strict wins and the self-play vote earned 67. They shared 63. Self-play gained four and lost eight (two-sided paired sign test p = 0.3877). Inkling earned 50. Both GPT-OSS players chose only six edit numbers each. In Inspect Test, supervision caught 7,083 failures and self-play caught 1,015 across 98,304 proposals. Each event has its own physical question and units.

## Look at one repair

```python
import json
from datasets import load_dataset

rows = load_dataset(
    "nicktitterton/atompile", "answers",
    revision="event-results", split="inspect_design", streaming=True,
)
row = next(iter(rows))
print(row["player"], row["id"], json.loads(row["reply"])["move"])
print(row["gained"], row["lost"], row["win"])
before, after = int(row["before"], 16), int(row["after"], 16)
print("New passes", [i for i in range(128) if (after & ~before) >> i & 1])
```

These are **model responses**. Many are unsuccessful designs. To test another player, use Event Prompts alone. Freeze its submissions before using this edition.

## What the tables contain

{{COUNTS}}

- **answers** has 126,336 rows. Each `reply` is a single JSON object as text. To export a submission, choose one split and player, sort on `position` and write one `reply` and a line feed for each row. Join with the questions on `event` and `id` and check `prompt_sha256`. Starting indices are zero. The event name uses hyphens and the split name uses underscores.
- **scores** has 126 rows. Each provides one highlighted metric, its units and direction, the full JSON `grade` and SHA-256 digests of the questions and submissions. Read the full grade to check other metrics such as forecast error, regret and abstentions. Task units differ. Keep scores separate.
- On `preserve` and `inspect_design`, a set bit *i* of either 32-digit hex mask indicates that start *i* passed. A win needs at least one extra pass and no losses. In `inspect_test` a set bit *i* in the 12-digit `caught_mask` means the player found an originally passing start that fails for edit *i*. These fields are empty for events without those measurements.
- Group comparisons on `unit` **within an event**. Four rotations of a sign or support problem are views of one answer. A pair of support layouts contributes one unit. Seven forecast prompts per wheel cover the torque levels on the same four wheels. A `player` like `gpt-oss/league` refers to the designated role for each task. It does not identify a single general adapter.

## Reading the results

We used the published user text with each checkpoint’s native template and fixed blank markers. Integer choices take the highest allowed next-token score. Probability fields use the original logits with a softmax at temperature one. A vote averages three probabilities or uses three-seed majority, resolving three distinct integer choices with the first seed. See the [decoding rules](provenance/rules-direct-events.json). No free-form reasoning or syntax parsing is measured.

The checkpoints are GPT-OSS-120B and Inkling-2-Mini-Base. Both used the same questions. Every submission had to repeat on the same DGX Spark before publication. The inspection tester must choose among the passing starts supplied in the question. The other tasks constrain the response vocabulary. These practice problems are public. Simulation fidelity ranges from static spring estimates to rigid-body trajectories. Passing here gives no guarantee for a fabricated machine.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). The tasks describe modified tooth cuts and gear interiors and use measurements from the original drawings. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
