# AtomPile Fine Brakes

**Work in progress.** The first pass through the gear designs used a 20 fs step. This archive lets you check which answers survive two finer field estimates at 5 and 1.25 fs. It also includes 6,400 direct contact launches on five gears. [Study and Python examples](https://github.com/NTitterton/atompile/blob/main/docs/fine-cuts.md#compare-an-individual-start) · [Random panel rules](provenance/rules-fine-cuts.json) · [Shortlist protocol](provenance/rules-rim-survey.json)

The top single and double edit lists are sensitive to time step. Only two of the 24 leading double edits at 20 fs stayed in the first 24 on both finer grids together. The gear ranked 395th originally led with 85 starts, then fell to 79 with direct contact. The matched-work nomination passed 84 direct starts against Uniform’s 81. It tied the reference at 1.25 fs, missing the requirement for a gain at both steps.

{{COUNTS}}

## What the rows mean

- `pairs/test` contains the 1,092 distinct wheels chosen by four designers on the same 480 held-out drawings. `moves/test` links their 1,920 choices to those wheels. Other completions have no fine measurement in this split.
- `pairs/repeat` contains all 1,129 oriented drawings within two changes of Uniform. This includes rotations and the control. `ranking/repeat` ranks the 48 singles separately from the 1,080 doubles. Its gains and losses refer to Uniform. In `pairs`, gains and losses instead compare each wheel with itself at 20 fs.
- The three measurement groups are `screen`, `short` and `fine` in order of decreasing time step. A start must pass all five loads to earn credit. The fourth entry in the pass and credit vectors counts only starts successful at both finer settings. Divide the first three credit totals by 128 million and the last one by 256 million to obtain mean work credit over 128 starts. The 2,221 orientations cover 4,264,320 field launches, counting the control once at each step.
- In each pass mask the low bit is start zero. `starts/settings` identifies the opening, drive and initial motion. The energy triples for five passes are supply, brake work and useful uniform work in microelectronvolts. The ranking table keeps two sums per fine step on shared successes, uniform work first and supply second. Use arbitrary-precision integer products to compare those ratios.
- `launches/reference` covers Uniform, `launches/final` the earlier search and learned entries, and `launches/survey` the two full-survey nominations. These rows use direct rigid contact and floating-point energies in eV. Each row includes its original launch result.
- `rotors` and `cuts` contain the parts and edit rules. `plans` stores the exact settings, choices and reports. Read the [data guide](https://github.com/NTitterton/atompile/blob/main/docs/data.md) for partial downloads.

The selections and original screens overlap [Five Brakes](https://huggingface.co/datasets/nicktitterton/atompile/tree/five-brakes). The random and repeating panels answer different questions. Public scores prevent blind evaluation on these drawings. Hold out fresh drawings for future policies. These are simulated rigid parts with fixed mounting. Passing a check gives no assurance about fabrication, deformation, temperature or sustained motion.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
