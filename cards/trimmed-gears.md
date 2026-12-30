# AtomPile Trimmed Gears

**Public practice data, work in progress.** Take a diamond gear with nine openings and make it lighter. At each step remove one short carbon chain, replace the terminal hydrogen and leave the teeth alone. Two policies try to preserve either the weakest direction or the mean stiffness. The spring score guides the cuts. A separate AIREBO test checks the finished designs under torque.

[Repeat the design decisions](https://github.com/NTitterton/atompile/blob/main/docs/trimmed-gears.md) · [Compare drawings](https://github.com/NTitterton/atompile/blob/main/docs/edge-trimming.md) · [Selection plan](provenance/edge-trimming-plan.json) · [Results](provenance/edge-trimming.json)

Of eight trims, three passed all eight opposed pushes and releases at 1,000 pN nm. The lightest passing moving pair was **122,612.813 Da**, after 31 chain cuts on the weakest-direction path. That saves 1.97% from the starting pair and 10.07% against a solid interior with the same trimmed teeth. At the same 90% limit the mean policy passed four of eight. Each positive push on that drawing left a displacement near 0.162 Å. Its slightly better minimum spring stiffness did not predict the missed returns. The two 89% candidates returned after every push but each exceeded the twist ceiling twice.

{{COUNTS}}

## Inspect the first move

```python
from datasets import load_dataset

cuts = load_dataset("nicktitterton/atompile", "cuts", revision="trimmed-gears",
                    split="weakest", streaming=True)
for r in cuts:
    if r["step"] > 0:
        break
    print(r["chain"], r["status"], r["saving_mDa"], r["selected"])
```

Both searches begin on the same 125,077.509 Da pair. At each step retain the list of alternatives, including rejected chains. Subtracting the displayed saving from the parent gives a proposed pair mass in millidaltons. A chain excluded by balance has no spring calculation. The four stiffness values are in Å² in sector pair order 04, 15, 26, 37.

## What belongs together?

* `cuts/weakest` and `cuts/mean` include 2,604 options over 139 steps, including 728 rejected on balance. Chain indices refer to the uncut lattice. Recover the ordered deletions and all four mass milestones with the reader.
* `heritage/free` repeats the 1,152 free proposals from [Rim Limits](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-limits) to check the separate control selection. The controls get the exact mass of a regular gear as an upper limit. Keep the empty 90% comparison.
* `plans/settings` stores the rules for the fixtures, the original nominations and scores, and the new choices. `rotors/geometry` stores the S8 driver, starting gear, five regular controls and twelve new nominees. Only the driver lists its own mass. The other rows give the mass of the moving pair, including hydrogens.
* `loads/followup` has two signs for four opposing pairs and a second distribution over the rim. Only the four pairs count toward the primary decision. `trials/followup` includes the attempted loads, failures and releases. `states/followup` stores the available original-order coordinates (Å) and internal forces (eV/Å) with a digest. The applied loads and fixed hub are separate.

These are related drawings with the same mounting, outer shape and source lattice. Repeated control measurements and reused training examples are not independent observations. The simulator tests isolated deflection and recovery. It cannot establish successful rotation or material durability.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
