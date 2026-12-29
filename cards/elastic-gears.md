# AtomPile Elastic Gears

Can you change how far a gear bends without making it heavier? Trace an edit to its carbon sites. Follow every attempted repair. Reconstruct a complete force calculation on one follower, including rejected or unresolved outcomes.

[Read one trial](https://github.com/NTitterton/atompile/blob/main/docs/elastic-gears.md#read-one-complete-trial) · [Lighter gears](https://github.com/NTitterton/atompile/blob/main/docs/lighter-gears.md) · [Regrow](https://github.com/NTitterton/atompile/blob/main/docs/regrow.md) · [Local loads](https://github.com/NTitterton/atompile/blob/main/docs/sector-flex.md) · [Initial relaxation](https://github.com/NTitterton/atompile/blob/main/docs/sector-restarts.md)

**Public practice data.** These are simulated variations on one H16 follower. The stock S8 driver enters the pair mass. The force tests isolate the follower at zero temperature. They leave contact during rotation, long-term stability and fabrication open.

In two quasistatic cycles, one pair was 15.54% lighter than the reference and met the chosen deflection and return limits. The 25 distinct repairs of two lighter failures all recovered but still bent too far. In a separate free-rim test, seven of 36 edits increased the measured stiffness on both selected arcs at both amplitudes. The spring model flagged fifteen two-arc successes, three of which carried through. Two drawings stopped early. A second route to zero kept all ten comparable arc grades, with two additional measurements unavailable on the first path. These results describe a few related gears and several different loading conditions.

{{COUNTS}}

## Read the metadata without downloading all the atoms

```python
from datasets import load_dataset
import json

trials = load_dataset("nicktitterton/atompile", "trials", split="regrow",
                      streaming=True, revision="elastic-gears")
for q in trials:
    print(q["id"], q["pair_mDa"] / 1000, q["saved"], q["planned"],
          json.loads(q["result_json"]))
```

### From site indices to forces

- `rotors` holds the original driver, original follower and tooth-edited reference. The supplied IDs in `body_carbons` count from zero on the tooth-edited reference. Delete those carbons and regenerate terminal hydrogens in the recorded order. A mass in mDa includes both final rotors.
- Each row of `trials` fixes one test and its drawing. In the same split of `readings` and `states` start at `offset` and take `saved` rows. A stop before the first state gives zero rows. A prefix can have coordinates and forces without an energy or scalar result. Keep the failure status. Each available state has an independent SHA-256 over its original six float64 values per atom.
- Positions in Å and bare AIREBO forces in eV/Å use the finished drawing order. The applied loads are external. The [Python reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/elastic_gears.py) checks each measurement and restores ASE snapshots. `rules` supplies tolerances and the initial search context. Keep splits aligned by ID. A gear can appear in more than one experiment.

### What kind of load?

| Split | What moves | What the measurement means |
| --- | --- | --- |
| `lighter`, `regrow` | The outer rim rotates as one piece, the hub is fixed and the interior relaxes | Follow two signed load and release cycles. Deflection in millidegrees is relative to the first unloaded state. Check the holding torque and residual displacement. |
| `direct`, `restart` | Only the central carbons are fixed. Tangential forces act on one arc at a time. | Test a parent and an edit on two opposite arcs. Each force direction stays fixed as the atom moves. Distinguish actual and nominal moment in pN nm. The restart split uses a second route to the unloaded state. |
| `control` | Unthinned reference with a local load | Compare two numerical methods and a restart, including the first stalled calculation. |

`twists` stores energies and torques at five prescribed angles for six designs. `wide` tests what happened to cases that reached an angle limit. `probes` checks energy differences under small perturbations. These diagnostic records are separate from the load cycles.

### Search histories

`thinning` follows 3,072 attempts to remove material. `swaps` records 144 rounds of equal-composition moves, including the rejected candidates. `paths` stores 30 Regrow trajectories across two starting gears. `queries` stores the restricted model responses for 542 different questions. The [history reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/elastic_search.py) can restore the accepted and rejected changes. The model had a choice of six edits. A whole-rim harmonic estimate governed acceptance. AIREBO testing came after the final submissions were fixed.

Leave measured outcomes, accepted actions, logits and solver traces out of model inputs when predicting them. Group the entire related search, including intermediate drawings, by origin before splitting. These examples and answers are public. Reserve new geometry families for prospective evaluation.

The drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We removed tooth rows and interior sites, moved carbon chains and added hydrogen caps. Keep [the original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv) · [Load cycles](provenance/rules-compliance.json) · [Local loads](provenance/rules-sector-flex.json)
