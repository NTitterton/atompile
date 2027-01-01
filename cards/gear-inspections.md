# AtomPile Gear Inspections

**Work in progress.** Inspect one previously successful launch after changing a tooth on a 16-tooth carbon gear. The release includes 2,048 evaluation drafts with all 48 alternative edits per draft. Every tester commits to one launch for each candidate before the outcomes are known.

[Study and Python example](https://github.com/NTitterton/atompile/blob/main/docs/one-inspection.md#inspect-a-gear-from-tables) · [Plan](provenance/rules-one-inspection.json) · [Submissions](provenance/inspection-choices.json) · [Results](provenance/one-inspection.json)

On 98,304 proposed edits, self-play detected 48,935 regressions using one inspection each. Margin-aware ridge detected 52,781. The first 32 drafts were also checked at 5 and 1.25 fs, with 616 and 654 detections respectively that held up at both steps. Two drafts have additional direct contact trials. The finer checks reuse the decisions. Keep related edits together when evaluating a new method.

## Try a question

```python
from datasets import load_dataset

questions = load_dataset(
    "nicktitterton/atompile", "questions", revision="gear-inspections",
    split="tester", streaming=True,
)
print(next(iter(questions)))
```

Switch to `designer` to propose a change. The suffix of each question ID gives its zero-based draft index. Keep each draft together with all edits and rotated copies.

{{COUNTS}}

## Table guide

* `requests` contains the original evaluation inputs. `starts` defines 128 launch conditions. `rotors` and `cuts` reconstruct the edited gears with zero-based bonds and positions in angstroms.
* `training` covers 512 earlier drafts and 2,048 Preserve drafts. A teacher can fall back to an edit with two or more gains and one loss when there is no strict win. Restrict to `strict` if losing a pass is unacceptable.
* `predictions` and `decisions` contain the recorded submissions. `trials` includes each evaluation draft and all 48 edits. Do not expose the edited outcomes or `plans` to a player before it has answered.
* `refinements` compares the first 32 drafts and their edits at smaller steps on a finer grid. `launches` records a limited direct contact check. The simulated starts share a single family of gear designs. Results cannot establish manufacturing feasibility or lifetime.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
