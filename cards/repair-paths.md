# AtomPile Repair Paths

**Public research edition, work in progress.** Try three changes to a gear. Keep a change only if more launches work. When a proposal fails, try something else on the last working drawing.

[Read the study](https://github.com/NTitterton/atompile/blob/main/docs/three-repairs.md) · [Rules](provenance/rules-three-repairs.json) · [Three-turn outcomes](provenance/three-repairs.json) · [Finer estimates](provenance/three-repairs-steps.json) · [Direct contact](provenance/three-repairs-direct.json)

Nine policies each tried three edits on the same 128 drafts. This archive covers **3,456 proposals**, including rejected ones. There are 1,534 distinct measured drawings. Each is an equal-mass variant of an H16 follower driven by S8 with a nominal 925 pN nm brake. All results are rigid-body simulations.

The local geometry estimate improved the total by 886 starts at the 20 fs screen. Fixing its ranking at the first turn improved the total by only 762. The original neural correction gained 881 and the centered self-play ensemble gained 867. The latter recovered 1,140 previously failing starts and lost 273 that had worked. An improvement in the total can hide regressions.

Requiring each start to work at both 5 fs and 1.25 fs, the installed paths gained 834 starts for the local pairs, 828 for the original correction and 792 for the centered ensemble. These are grid estimates. Direct forces covered one preselected draft, three policies and five distinct drawings. The third proposals gained five starts and lost five, or gained six and lost six. All three policies kept the original gear.

## Read the observation before an edit

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "openings",
                    revision="repair-paths", split="second", streaming=True)
q = next(r for r in rows if r["id"] == 1174 and r["policy"] == "league")
print(q["prompt"])
assert not int(q["eligible"], 16) & (1 << 31)
```

The earlier action 31 exchanged ten passes for ten new failures. This input still describes the original gear. The mask excludes action 31 from the second attempt. Read only the requested opening to score a new proposal on that observation. Running a new policy for three turns requires measurements of its own edits.

{{COUNTS}}

## Reuse and limits

- `requests` gives the original observations, with IDs 1,168 to 1,295. The three sets of `openings` contain the installed drawing, prompt and eligibility mask for each learned policy. They exclude proposed actions and their outcomes. The proposals on these evaluation trajectories are now public.
- `predictions` contains 337,824 raw scores for 391 distinct inputs. Read the split for the source turn of an opening. Within that batch, offset zero means the first group of 16 model rows. The 336 interaction coefficients come from the 512 training groups in [Start Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs/data/trials/train).
- Read `attempts` in order within each draft and policy. Action `j` changes tooth `j // 3` to option `j % 3` among the three remaining digits in ascending order. The `gain` and `loss` columns describe the proposal relative to its parent. The `starts` column describes the installed drawing after that decision.
- Launch masks encode 128 cases, least significant bit first. `starts` describes the initial conditions. The `outcomes` and `refinements` tables contain estimates for the same drafts and proposals. They do not cover untried alternatives. Use the original installed sequence for regrading. The direct subset covers only the first draft and the proposals of three specified policies. The rotors use local coordinates in Å and zero-based bonds.
- Hold out entire drafts. The exclusion tables and rules let you reproduce the sampling, including separation of the three-edit neighborhoods under cyclic rotation. Measurements from these short trajectories cannot establish fabrication feasibility or service lifetime.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
