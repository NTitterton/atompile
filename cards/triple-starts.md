# AtomPile Triple Starts

**Work in progress.** How accurately can three tooth cuts predict a reverse start under load? Can a model trained to design gears predict those same failures?

[Direct test](https://github.com/NTitterton/atompile/blob/main/docs/three-neighbors.md) · [GPT-OSS forecasts](https://github.com/NTitterton/atompile/blob/main/docs/tooth-grades.md) · [Portable scorer](https://github.com/NTitterton/atompile/blob/main/examples/benchmark/three_neighbors.py)

A forecast using three tooth cuts matched all 3,072 direct launches. All 1,376 failures violated the clearance threshold. On 1,152 questions about unshown combinations with examples alone, the original GPT-OSS got 599 correct and the self-play ensemble got 592. The constant pass baseline got 656. The group uses a single starting orientation, drive and direction.

## Try the held triples

```python
from datasets import load_dataset

rows = list(load_dataset(
    "nicktitterton/atompile", "grades", revision="triple-starts",
    split="held", streaming=True,
))
for name in ("prediction", "examples_base", "examples_league", "rule_league"):
    print(name, sum(r[name] == r["passed"] for r in rows), len(rows))
```

Each of 16 backgrounds keeps 13 cuts fixed. Take every assignment of four cuts at site 8, two at site 9 and four at site 10 on a 16-tooth driven gear. Keep the same opening 0, reverse rotation from rest, prescribed speed on the driver, fixed shafts 81.5 Å apart and −5.75 Å axial displacement. Apply one of three resisting torques. Magnitudes in the tables are in pN nm. Keep the same wheel across all settings. Positions start at zero.

### What the tables mean

- **grades** has one row per drawing and brake. A pass requires both 5 fs and 1.25 fs launches to pass the motion, supply and clearance checks. `prediction` is the three-cut rule found on an earlier sample of wheels. `held` excludes the eight triples in the historical examples, leaving 1,152 cases. The 384 `shown` cases use the same eight triples as those examples in new surroundings. Neither set is an unseen benchmark after publication.
- **examples** contains earlier outcomes for those triples at each brake. Read their original measurements in [Contact Checks](https://huggingface.co/datasets/nicktitterton/atompile/tree/contact-checks).
- **questions** holds 384 prompts per instruction mode. In `examples` the model sees eight examples. In `rule` it also sees the proposed rule. Each prompt lists 16 options. Take both mappings of digits to labels and both orders of the options. `pass_digit` tells you which digit denotes a pass.
- **logits** links to the prompts by `prompt_id`. The arrays `zero` and `one` keep the two original binary32 scores for each option, in presentation order. Use pass minus fail rounded to millionths, summed across four presentations and the applicable seeds. A strictly positive sum predicts success. `base` is GPT-OSS-120B. `supervised`, `fixed` and `league` each combine three adapters trained to choose designs. All players stayed frozen during this task.
- **launches** keeps both step sizes, the original motor record and closest contact for each seated launch. Join to **grades** using `drawing` and `brake_pN_nm`. Use **starts**, **rotors**, **wheels**, **cuts** and the [reader](https://github.com/NTitterton/atompile/blob/main/docs/three-neighbors.md#read-the-forecast-tables) to reconstruct the parts. **plans** contains the study protocols, original score summaries and source hashes.

Hold out entire background families in future splits and check for overlapping triples if measuring transfer to an unfamiliar pattern. A result on one reverse start of a rigid pair cannot establish that a flexible gear will work in use.

## Tables

{{COUNTS}}

## Credits

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). New cuts at the teeth and core include added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
