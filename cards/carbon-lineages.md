# AtomPile Carbon Lineages

**Work in progress.** Trace how a gear changed as two search procedures repeatedly moved carbon chains around four known wheels. Each wheel has the same teeth, an unchanged driver and a total mass of 121,998.151 Da. All descendants differ from Move 42 in at least one carbon position outside the earlier 97 paths. This is a computational study of a single family of designs.

[Study and examples](https://github.com/NTitterton/atompile/blob/main/docs/evolving-paths.md#retrace-an-exchange) · [Search plan](provenance/rules-evolving-paths.json) · [First round](provenance/evolving-roots.json) · [Force tests](provenance/evolving-paths.json)

Across 3,072 visits the two searches explored 2,447 distinct wheels. Three starts converged on the only wheel that met all eight spring limits. In the separate force test that wheel bent too far on both signs of diameter 2–6. All ten tested designs missed those same two checks. Self-play chose wheels passing 21 of 32 signed tests, compared with 24 for direct ranking by spring margin. The repeated choices count once per starting wheel here. Across distinct drawings, 46 of 80 signed tests passed.

## Follow a lineage

```python
from datasets import load_dataset

visits = load_dataset(
    "nicktitterton/atompile", "edits", revision="carbon-lineages",
    split="geometry", streaming=True,
)
first = next(iter(visits))
print(first["root"], first["arm"], first["generation"])
print(first["parent"], first["remove"], first["fill"], first["carbon_sha256"])
```

A visit records one attempted simultaneous spring calculation. A drawing is identified by the hash of the sorted list of absent carbon sites, encoded as little-endian signed 64-bit integers. Distinct visits can share a drawing. Start from the named four-cut parent and apply each removal and restoration in order. The indices refer to the uncut mask 963 follower. The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/carbon_lineages.py) does this and reconstructs the hydrogen caps and bonds from `edits`, `rotors`, `cuts` and `paths`.

{{COUNTS}}

## Tables and units

* Join `edits` and `springs` on `root`, `arm`, `generation` and `turn`. Generations begin at one, turns at zero. Center shifts are in angstroms. The four stiffnesses use the study’s harmonic network. `lower` bounds the four reciprocal stiffnesses from below and is absent for shuffled proposals. The estimated and measured network margins use 10⁻⁸ millidegrees. A missing network solution is a failed attempt.
* `menus` counts available exchanges, changes outside the original paths and examined moves per parent. It includes the rank digest and a breakdown of skips. Untried proposals and rejected geometries have no stiffness measurements.
* `pool` records the top seven representable finalists in each search over all rounds. `inputs` links each distinct gear to the model context. Several gears can have identical rounded inputs. The `questions` splits have four views per finalist. The mass is in millidaltons, torque in pN nm and predicted twist in millionths of a degree.
* `readouts` contains binary32 model scores in the original Eight Signs `test` split and the new `finalists` split. The second split includes historical controls at the end. See the `panel` in [the question receipt](provenance/evolving-questions.json) for the index and control lists. `forecasts` contains the probabilities and inspector weights. `tickets` links all seven choices per start to their drawings.
* `trials` keeps the signed static observations and releases for the selected drawings. `loads` grades each of the eight signs. Each starts independently at zero. Missing load and release records stay failures. `plans` includes outcomes.

The chosen sites reflect earlier evaluations. Use fresh starts for independent tests. Avoid splitting a branch, a shared carbon layout, a repeated input, its rotations or its load signs across training and test sets. These simulations cannot establish manufacture, lifetime or sustained operation.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Body and tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
