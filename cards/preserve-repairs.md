# AtomPile Preserve Repairs

**Public research edition, work in progress.** Can you fix a failed gear start without breaking any that already work? Change one tooth of a 16-tooth follower, keeping the moving mass constant. A proposal that gains ten starts and loses one earns no credit.

[Run the benchmark](https://github.com/NTitterton/atompile/blob/main/docs/protected-starts.md#try-the-preserve-questions) · [Study rules](provenance/rules-protected-starts.json) · [Results](provenance/protected-starts.json) · [A fixed challenger](provenance/one-challenge.json) · [Explicit instructions](provenance/keep-every-pass-result.json)

Each of the 2,048 drafts has 48 one-tooth alternatives. We tried **100,352 drawings** across 128 launches each, with an eight-tooth driver and a brake rated at 925 pN nm. The first comparison uses a 20 fs integration step and an estimated contact field.

Only 2,330 of the 98,304 edits repaired a start without a loss. The best possible single choice succeeds on 1,078 drafts. The combined estimate made 185 strict repairs, supervised GPT-OSS-120B made 178 and self-play made 152. Always testing condition 5 during training gave 150. Explicit instructions changed the self-play ensemble’s winning set but left its total unchanged.

Requiring no loss at either 5 or 1.25 fs and the same new success at both gave **52 wins for self-play and 57 for the combined estimate**. Thirteen of the original 152 self-play wins met this test. Thirty-nine other edits newly qualified. Direct contact calculations on the first two drafts gave zero wins to all four tested methods at either step. On one proposal the 5 fs estimate showed seven gains and no losses. Direct contact gave five gains and two losses.

## Start with questions alone

```python
from datasets import load_dataset

questions = load_dataset(
    "nicktitterton/atompile", "questions", revision="preserve-repairs",
    split="test", streaming=True,
)
q = next(iter(questions))
assert q["id"] == "preserve.0000"
print(q["prompt"])
```

The prompt file contains no answers. Numeric drawing IDs in the other test tables start at 1,296. Add 1,296 to the number in the question ID to find the same drawing. The shorter experimental prompts are in `requests`. Keep all proposals for a single draft in one split. These results are public practice data.

{{COUNTS}}

## Follow the decisions

- In `trials` the original is action −1. Action `j` changes tooth `j // 3` to option `j % 3` among its three other digits in ascending order. Read the pass mask as hexadecimal, with launch zero at the low bit. Look up launch IDs in `starts`. Compare the actual identities before and after the edit.
- `training` covers 512 earlier [training groups](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs/data/trials/train) with 48 actions and eight challenges per group. The transition counts and 336 local coefficients support the estimate. The evaluation neighborhoods are separate.
- `predictions` includes 5,849,088 logits for the original and shifted observations, explicit instructions and fixed-challenge training. `decisions` includes combinations where only the conditional estimate or only the neural model sees the shifted observations. Grade every decision against its own original draft.
- [Shorter steps](provenance/protected-steps.json) cover four designers plus the original, with matching choices evaluated once per draft. [Direct contacts](provenance/protected-direct.json) cover the first two drafts and selected proposals. The rotors have local coordinates in Å and zero-based bond indices. The short rigid-body calculations cannot establish durability or feasibility of manufacturing.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
