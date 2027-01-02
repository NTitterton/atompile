# AtomPile Contact Checks

**Work in progress.** Can shortening the integration step change a decision about an individual gear launch? When two atoms nearly touch, which tooth does the measured atom belong to?

[Reader and worked example](https://github.com/NTitterton/atompile/blob/main/docs/contact-checks.md) · [Opposite Teeth](provenance/opposite-teeth.json) · [Shared Gains](provenance/shared-gains.json) · [Brake Steps](provenance/brake-steps.json)

The predicted change in which tooth to edit occurred on **0 of 64 drawings**. At opening 0 the edit at tooth 9 helped 14 at the nominal brake, four after increasing the brake by 0.1%, and none at +0.5%. Opening 8 passed throughout. In the separate five-brake study, adding a 1 fs requirement left 79 starts on Uniform and 76 on Cold. Of 195 cases chosen for disagreement at 5 and 1.25 fs, 53 changed grade twice over four steps. These counts describe selected rigid gear simulations.

## Read the disputed cases

```python
from collections import Counter
from datasets import load_dataset

data = load_dataset(
    "nicktitterton/atompile", "matched", revision="contact-checks",
    split="disputed", streaming=True,
)
print(Counter(r["pattern"] for r in data))
```

Each row fixes a drawing, opening, drive, initial condition and brake. Read `pattern` left to right in order of decreasing step size. A 1 means the run passed the contact, motion and supply checks. Position in the string identifies a time step, never another start.

| Split in `matched` | Cases | Step sizes in fs | Selection |
| --- | ---: | --- | --- |
| `opposite` | 2,600 | 5, 1.25 | Two openings × five loads × 260 wheels. Includes four earlier control wheels. |
| `shared` | 1,408 | 5, 1.25 | All 128 starts on 11 related wheels selected in a repair study. |
| `disputed` | 195 | 5, 2.5, 1.25, 1 | Every disagreement between 5 and 1.25 fs in the eight-wheel brake panel. |
| `complete` | 795 | 5, 1.25, 1 | All five brakes on 159 wheel and start combinations that passed every earlier setting on Uniform and Cold. |

## Trace a decision to the atoms

The 11,181 rows of `launches` contain 5,200 opposite-tooth measurements, 2,816 shared-gain measurements, 1,185 shorter-step measurements and 1,980 references from [Brake Tolerance](https://huggingface.co/datasets/nicktitterton/atompile/tree/brake-tolerance). Join `steps` to `reference` by `drawing`, `start` and `brake_pN_nm`. The `record` field contains the raw motor record as JSON. The `opposite` split also includes `closest_record` with the saved minimum frame and closest atoms by scaled distance.

The [CPU reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/contact_checks.py) cuts the two original rotors using the recipe and each wheel code. At a saved contact it checks the atom indices, elements, displacement, scaled distance, membership of the variable tooth and whether any other pair was closer at that instant. Verifying the entire trajectory requires running the solver. A completed trajectory can fail the design checks.

These rigid simulations are short. They do not establish real device performance. The groups have different selection rules. Keep the same rotations, related edits, historical controls and step refinements together across datasets. The plans contain answers. Avoid using them as unseen evaluation problems.

## Tables

{{COUNTS}}

## Credits

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). New cuts at the teeth and core include added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
