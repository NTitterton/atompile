# AtomPile Support Repairs

**Work in progress.** Can two damaged wheels benefit from different supporting paths? Cut five carbon chains from a 16-tooth gear and restore one path. Each accepted wheel and its driver together weigh 121,998.151 Da. The force field acts on the wheel in isolation.

[Read the experiment](https://github.com/NTitterton/atompile/blob/main/docs/paired-supports.md#rebuild-the-repaired-gears) · [Repair rules](provenance/rules-paired-supports.json) · [Scored repair choices](provenance/paired-supports.json) · [Force tests](provenance/support-forces.json)

On the 160 test drawings, the best repair differed between the wheels of 26 of the 80 pairs. A local gain rule and the three trained design ensembles made the same 160 choices and picked the best estimated repair 113 times. None of 640 repairs met every estimated twist limit.

The force-field panel covers every option on four drawings from two pairs. Of 128 signed tests, 60 passed, including 35 outside the predicted band. Five failed to yield valid loads and stayed in the denominator. No wheel passed more than four of eight tests. These measurements describe isolated wheels under load.

## Start with one question

```python
from datasets import load_dataset

questions = load_dataset(
    "nicktitterton/atompile", "questions", revision="support-repairs",
    split="repair", streaming=True,
)
print(next(iter(questions))["prompt"])
```

Use `challenge` for the second track. Supply only one question at a time. A repair chooses one of four displayed restorations. A challenge names the weakest of four diameters for each option. Four presentations per prompt rotate the menu. Keep both sides of each matched pair, all options and all presentations in the same split. Each margin is the smaller signed distance to 20 or 40 millidegrees of twist. Positive margins pass the twist check.

{{COUNTS}}

## Reuse the tables

* `inputs` and `targets` join by layout ID. Both have `train` and `test` splits. Test requires removing chain 15. The target is a four-by-four matrix in units of 10⁻⁸ millidegrees, first by repair, then diameter. Use the worse of both signs. The limits for the learning game are ±10 millidegrees. A missing elastic response gets the lower limit.
* `rotors`, `cuts`, `paths` and `programs` use the `geometry` split. Reconstruct eligible wheels from two reference parts with zero-based atom indices and local coordinates in ångströms. The first five path IDs index 20 cuts and the final ID indexes 77 possible restorations. Rejections retain a reason.
* `springs` records each eligible program’s four directional responses. Match by integer program ID. The separate full-inventory search appears in `nominations`. It uses test drawings too. Keep it out of the training split for the matched task.
* `readouts` stores 20 float32 logits from each player per presentation. `decisions` records the restoration ID or the four diameter indices in physical menu order. `plans` contains original settings, reports and answers. Use the [portable scorer](https://github.com/NTitterton/atompile/blob/main/examples/benchmark/restore_support.py) to compare a new submission.
* `trials` and `loads` contain force records and one row per signed load. `search` follows the full inventory and `repair` tests every option for the first four held-out drafts. These two studies can test the same drawing. Group by gear before counting independent machines.

The spring estimates and static AIREBO tests have different meanings. A force test requires an intact wheel, a resolved load within the band and a safe return. Neither test demonstrates rotation, lifetime or manufacture. All drawings share one parent lattice. Scores on these public cases measure reuse and reproducibility.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Body and tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
