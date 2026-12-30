# AtomPile Rim Responses

**Public practice data, work in progress.** Follow a carbon edit from a spring estimate to a pair of simulated loading cycles. Compare each released atom with its own resting position. Each local load starts at the same zero on one drawing. Each release starts at the corresponding loaded geometry.

[Read one release](https://github.com/NTitterton/atompile/blob/main/docs/rim-responses.md#read-one-release) · [Reinforcement search](https://github.com/NTitterton/atompile/blob/main/docs/reinforce.md) · [Recovery](https://github.com/NTitterton/atompile/blob/main/docs/rim-recovery.md) · [All eight arcs](https://github.com/NTitterton/atompile/blob/main/docs/rim-arcs.md)

An engineering search found a passing pair at **113,836.780 Da**, 16.50% below the reference mass. The outer rim of the isolated follower rotated as a unit in this test. The interior was free to relax. The simulation does not show that the gear can operate under the same load during rotation.

On the free rim, **308 of 320** direct and **91 of 96** restarted releases returned. The two series overlap in geometry. At all 17 misses the gear settled to a lower energy and at least one atom stayed more than 0.15 Å from its original position. Every miss followed a positive signed torque under this convention. [Read the comparison](https://github.com/NTitterton/atompile/blob/main/docs/rim-recovery.md#which-gears-returned). The separate three-gear panel recovered after all 96 pushes. At 1,000 pN nm all three bent too far on all eight arcs.

{{COUNTS}}

## Start with the light tables

```python
import json
from datasets import load_dataset

for trial in load_dataset("nicktitterton/atompile", "trials",
                          revision="rim-responses", split="reinforce", streaming=True):
    print(trial["pair_mDa"] / 1000, trial["saved"],
          json.loads(trial["result_json"])["status"])
```

- `rotors` holds three starting geometries. In `trials`, `body_carbons` lists deleted carbon IDs on the tooth-edited reference. The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/rim_responses.py) reconstructs each finished follower and its hydrogen caps. Pair masses include the common driver.
- The small `readings` table holds scalar measurements for every saved point. In `states`, positions in Å and bare potential forces in eV/Å retain each finished gear’s atom order. From either table take `saved` rows starting at `offset` in the same split. Check `failure` and `stops_json` for unmeasured states before computing success rates.
- The `reinforce` and `travel` splits represent two consecutive whole-rim cycles. The latter repeats selected drawings with a wider numerical travel limit. Keep the two verdicts separate. `parents`, `steps`, `proposals` and `history` support [replay of the discrete repair search](https://github.com/NTitterton/atompile/blob/main/src/atompile/rim_edits.py).
- The `direct` and `restarted` splits use two paths to the initial minimum and two opposite sectors per drawing. The `arcs` split tests eight sectors per drawing. Only hub carbons are fixed. External forces act along the initial tangents. Use `start` and `step` to follow signed loads and their separate releases. A load expressed in pN nm is nominal. Actual axial moments use the deformed coordinates.

The 468 starting and loaded states in `direct` and `restarted` also appear in [Elastic Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/elastic-gears). Other studies share structures and search ancestors. Group by origin and carbon identity before splitting. Exact `state_sha256` matches indicate duplicate atomic arrays. All results are public and unsuitable as a private evaluation. Zero-temperature relaxation does not establish recovery time, irreversible damage, thermal lifetime or practical fabrication.

The gear geometry derives from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Changes include tooth cuts, interior cavities, restored carbon chains and hydrogen caps. Keep [the original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv) · [Reinforce](provenance/rules-reinforce.json) · [Local unloading](provenance/rules-rim-recovery.json)
