# AtomPile Edit Ranking

Can a model make a better gear when it rates one edit at a time? A player chooses among six ways to move carbon between two paths through the same gear. Each offer keeps carbon, hydrogen and carbon bond counts fixed. Compare the original six-way question with a separate question about each edit, with or without its rank within the menu.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/edit-ranking.md) · [Table guide](https://github.com/NTitterton/atompile/blob/main/docs/ranking-tables.md) · [Protocol](provenance/edit-ranking.json) · [Results](provenance/results.json) · [GPT-OSS adapters](https://huggingface.co/nicktitterton/nanollm/tree/ranking-players)

{{COUNTS}}

## Read an edit

```python
from datasets import load_dataset

games = load_dataset("nicktitterton/atompile", "games",
                     revision="edit-ranking", split="train", streaming=True)
r = next(iter(games))
print(r["ranked"][0])
j = r["order"][0]
print("Option", "ABCDEF"[j], r["options"][j]["carbon_sha256"])
print(r["passed"][j], r["score"][j])
```

Only the text goes to a player. The remaining fields give away the answers. A ranked request includes counts of other options with larger displayed gains and larger displayed net gains. Plain requests omit those counts. The original question displays all six together.

- `games` stores a parent gear, six edit paths, original prompt, plain and ranked prompts in canonical tuple order, the permutation back to physical indices and the complete responses. Option j always corresponds to letter j in ABCDEF, starting at zero. Each row lists missing carbon atoms by zero-based site ID in the tooth-edited H16. Add the new cut and undo the fill to recover the edited drawing.
- `rotors` holds S8, intact H16 and tooth-edited H16, including bonds, positions in Å and source information. The [Python reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/ranking_archive.py) restores the whole gear with hydrogen caps. Pair mass in thousandths of a dalton includes driver, follower and all hydrogen.
- `measurements` records sixteen sector spring tests per drawing, counts of carbon bonds and numerical checks on each solve. The first eight 45° arcs start from zero in counterclockwise order. The other eight start at 22.5°. Spring values use uncalibrated units.
- `coefficients` stores both fitted regressions. `decisions` gives every control and model choice, the original physical index and all restricted model logits. The tester's index identifies a sector. The table guide shows how to read each flat list.

## Scoring

A sector passes if an edit raises local stiffness by at least 0.2%. Half the score comes from passing all eight and half from the sector selected by the opponent. Evaluate a fixed choice at all eight sectors for the main score. The matched comparison averages training seeds and then weights each drawing equally.

On 335 new menus, the original self-play players averaged 0.503, individual ratings averaged 0.561 and individual ratings with counts averaged 0.602. Choosing the highest estimated net gain scored 0.758. The main gain varied by training seed and reversed in the largest search history. The new testers picked sector 1 in every game. Equal questions in different batches sometimes received different scores. Keep each canonical batch of six together. These scores describe a spring network at fixed composition. They give no evidence of a working drive or a lighter gear.

## Scope

The 996 training menus and elastic measurements also appear in [Sectors](https://huggingface.co/datasets/nicktitterton/atompile/tree/sectors). The 335 evaluation parents come from a later thinning search and have six new options each. We excluded previous complete drawings and exchanges. Related designs still overlap in their geometry, history and the carbon sites available for editing. Keep each menu and its family together in further comparisons. Use the original assignment for reproduction.

We committed the [menus](https://github.com/NTitterton/atompile/blob/dd3e8409b341b2664569c853b43aeb84c7ab0832/reports/ranking-menus.json), [two fits](https://github.com/NTitterton/atompile/blob/039432ef34110e57b02fbc156967b31ef2d48ee7/reports/ranking-fit.json) and [test choices](https://github.com/NTitterton/atompile/blob/a62a052e681631ba2fda2bc58167fba02bd3d0c7/reports/ranking-choices.json) before measuring the new response curves. These problems are now public practice. This is a linear static spring model of an isolated follower. It gives no evidence of sustained motion, elastic recovery under meshing, thermal stability or durability.

The atomic geometries derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The source files are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). We edited teeth, hollowed the body, exchanged carbon paths, rebuilt the hydrogen caps and simulated the elastic network. Retain the [original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
