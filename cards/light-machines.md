# AtomPile Light Machines

**Work in progress.** Can a lighter hydrocarbon gear bend within a specified band and transmit useful work from a standing start? This edition joins 126 equal-mass entries from five static studies. It follows one nominee from each group through the same drive test and includes the parent wheel and an intact control.

[Protocol](provenance/rules-light-drive.json) · [Pinned comparison](provenance/light-drive-panels.json) · [Results](provenance/light-drive.json) · [Geometry, grading and local replay](https://github.com/NTitterton/atompile/blob/main/docs/light-drive.md#rebuild-all-126-gears)

None of the five nominees passed every signed static test. Four ran all 32 starts for three intervals at both timesteps. They improved work per unit mass by 0.126% to 0.157% over the parent, with slightly less total work. A single missed start erased the advantage for the fifth. Keep the static tests and the drive scores separate.

## Read the tables

```python
from datasets import load_dataset

def read(name, split):
    return load_dataset("nicktitterton/atompile", name, revision="light-machines",
                        split=split, streaming=True)

for body in read("finalists", "geometry"):
    wheel = body["drawing"]
    tests = [r for r in read("matched", "confirmation") if r["drawing"] == wheel]
    print(wheel, body["mass_mDa"] / 1000, sum(x["passed"] for x in tests),
          sum(x["work_eV"] for x in tests) / 32,
          min((x["mean_torque_pN_nm"] for x in tests if x["passed"]), default=None))
```

The four numbers of interest are the pair mass in Da, starts passed out of 32, mean credited brake work per 672 ps and the lowest measured torque among paired passing launches. An assembly must pass eight signed static checks and all 32 starts to qualify for the torque ranking.

{{COUNTS}}

## What is included

* `rotors/geometry` stores three original parts with local Cartesian coordinates in angstroms and zero-based neighbor indices. The stock named `reference` has tooth mask 963. The 126 rows in `candidates/geometry` give removed carbon indices on that stock. Each body gets hydrogen caps. Use the linked reader for the exact atom order. `follower_sha256` identifies elements, positions and bonds. The eight rows per candidate in `loads/static` report static tests at ±1,070 pN nm. An in-range directional twist must also meet the release requirement. `plans/settings` includes the cohort sources, choices and drive summaries.
* The five nominees, Move 42 and the intact gear are in `finalists/geometry`. The candidates and Move 42 share a placement. The intact pair uses its own selected spacing. All drives use the same feedback program, nominal brake, 16 opening positions and two rotation directions.
* Join `starts`, `trials` and `signals` on `id` in the `confirmation` split. There are 448 trajectory settings, including attempts without an initial seat. `intervals` holds three slots per ID. Empty slots have `measured=false`. Controller signals include observations made after commands.
* Use `matched` for the 224 physical starts, 160 new and 64 reused from the nominal comparison in Shaft Trials. A miss on either grid gives zero credited work. On common successes the smaller mean torque, uniform work and brake work across the two grids are recorded separately. Energy uses eV. Torque uses pN nm. Failed checks, time steps and matched identifiers are retained.

## Limits

The static panels have different search budgets. A wheel’s row number reveals its rank. For new design tests expose only the geometry, known fixtures and requested loads, remove identifiers and keep related structures together. The controls reuse earlier measurements. Only the five nominees face the drive test in this study. These simulations cover isolated static responses and rigid motion under ideal mounting. There is no validation of physical fabrication or lifetime.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Body and tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
