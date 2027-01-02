# AtomPile Gap Repairs

**Work in progress.** A light hydrocarbon gear twisted slightly too far under both loads on one diameter. What changes when you put two carbons back? Inspect all 31 ways to restore that connection, plus 212 ways to move a chain and restore a longer one. Every design keeps the teeth fixed and fits the same mass limit. The [study](https://github.com/NTitterton/atompile/blob/main/docs/two-atoms.md#inspect-a-repaired-gear) follows [Second Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/second-gears).

[Rules](provenance/rules-two-atoms.json) · [Drawings](provenance/two-atoms-menus.json) · [Model choices](provenance/refill-ballot.json) · [Static results](provenance/two-atoms.json)

All 31 single-gap restorations returned after every load and twisted too far in both directions across contacts 2 and 6. One of the six additional exchanges, refill-5a9399720afc, passed seven tests and missed the eighth by 0.03235 millidegrees. No wheel qualified for a motor run. The other 206 exchanges have spring estimates only.

{{COUNTS}}

## Find one repair

```python
from datasets import load_dataset

wheels = load_dataset(
    "nicktitterton/atompile", "wheels", revision="gap-repairs",
    split="geometry", streaming=True,
)
first = next(r for r in wheels if r["group"] == "restore")
print(first["drawing"], first["atoms"], first["mass_mDa"])
```

## What is in the tables?

- Use `rotors`, `cuts`, `paths`, `parents`, `earlier` and `edits` to reconstruct every gear without opening the outcome tables. The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/gap_repairs.py) works from the stock coordinates and bonds. It adds hydrogens where cuts exposed bonds. Coordinates are in angstroms. Each entry in `wheels` gives the follower fingerprint and the total pair mass in millidaltons.
- Join `edits` and `springs` on `group` and `turn`, or on the carbon SHA-256. Each change uses indices on the same unedited carbon lattice. Only `restore` has an empty removal list. The three `add` groups exchange chains with a net increase of one, two or three carbons. See `seen_spring` and `earlier` for overlap with the earlier search.
- The 48 rows in `cases` are the shortlisted designs. Rounding estimated twist to microdegrees gives 43 distinct model inputs. The `forecasts` table has eight signed probabilities for each of four GPT-OSS-120B policies per case. In `tickets`, a spring baseline and the four policies make 20 nominations in all. A nomination is a selection for a physical trial.
- Join the wheel's `drawing` to `gear` in `loads`. Each tested wheel has eight signed trials at 1,070 pN nm. The `holds` table gives the states used to measure twist and recovery. All 31 direct restorations were measured. The three exchanges were measured only for nominated designs. Keep untested rows separate from failed trials.
- No gear qualified for a motor test. There are no motion tables in this study.

The `plans` table and the complete archive contain outcomes. The drawings share a common parent with Second Gears and the original Split Gears. Keep the families together when creating train and test splits. The static tests allow atomic relaxation. The motion test uses a rigid transmission. These simulations cannot establish how to build the machine or how long it will last.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Interior edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
