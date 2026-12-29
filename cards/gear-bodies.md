# AtomPile Gear Bodies

Which carbon atoms can leave a gear without losing the load path? This practice set traces 5,632 edits, twelve gear pairs, 55 static twist points, 99 loaded or unloaded equilibria and 7,680 rigid launches. It contains one family of drawings. **All questions, answers, failures and repeated measurements are public practice data.** There is no hidden model test in this edition.

[Reconstruct a body](https://github.com/NTitterton/atompile/blob/main/docs/gear-bodies.md#reconstruct-a-shape) · [Inspect the edits](https://github.com/NTitterton/atompile/blob/main/docs/body-topology.md) · [Five Loads](https://github.com/NTitterton/atompile/blob/main/docs/five-loads.md) · [Elastic response](https://github.com/NTitterton/atompile/blob/main/docs/compliance.md)

{{COUNTS}}

## A first example

```python
from datasets import load_dataset

data = load_dataset("nicktitterton/atompile", "pairs",
                    split="practice", revision="gear-bodies", streaming=True)
for r in data:
    print(r["body"], r["mass_mDa"] / 1000, r["retained"], r["compliance_status"])
```

Here `retained` is the fraction of reference torsional stiffness in an isolated fixed-angle test at ±0.1°. A null means no estimate. `compliance_status` is a different test. The rim must rotate by 20 to 40 millidegrees from the initial unloaded state under **each** signed 1,000 pN nm load, then return to within 0.2 millidegrees. Every atom has its own return tolerance of 0.001 Å.

At a prescribed speed every one of the ten pairs under the 90% mass limit passed all 32 starts at the largest setting, 1,200 pN nm. The worst-start mean brake torque ranged from 1,141.385 to 1,141.392 pN nm. With steady input torque none passed every start at any setting. The highest count for a lighter design was 25 of 32. Separately, five of eleven edited gears passed the initial elastic test. Spring-varied was the lightest at 122,318.586 Da for the pair. These tests treat motion and deformation separately.

## How to join the tables

- `rotors/geometry` gives the intact S8 driver, intact H16 follower, tooth-edited H16 reference and ten variants of the reference body. A rotor has local coordinates in Å and zero-based bonds. `retained` and `removed` here are **atom indices** on the named parent. The retained sites come first. Each subsequent H cap is 1.095 Å along a broken bond between the given parent sites. `pairs` joins to `rotors.id` with `driver` and `follower`.
- `proposals` has 2,560 opening programs and 3,072 edits chosen from spring energy maps. Follow `parent` using `id`. The cumulative `body_carbons` list always refers to the tooth-edited reference. A proposed deletion set can fail geometry or balance checks. Rebuild only constructed proposals. `proxy.score_A2` uses springs to rank shapes. The force measurements use AIREBO. `pairs.proposal` identifies the ten choices. Group by `carbon_sha256` to avoid duplicate drawings.
- `twists` stores the first and refined results for each body and fixed angle. `cycles` and `states` share `body`, `index` and `state_sha256`. The arrays use the order of `rotors` for that follower. Forces in eV/Å include the internal interactions at the clamped sites. No external balancing forces are added. Potential energies in eV exclude the applied work. Keep the nine states in their recorded order and the entire sequence in one split.
- `measurements` carries rigid motion results. Use `body`, `load_index`, `driver_start`, `drive`, `start` and `panel` as the physical key. Angles are in radians or teeth as indicated. Time is ps. Signed settings and measured mean brake torque are in pN nm. `admissible` records the original checks. `within_budget_pass` also requires supply at most 80 eV. The 384 reused starts come from the earlier nominal comparison. Replay launches are not extra rows.
- `tasks` contains JSON strings with the rules, physical lineup and scores for both exercises. The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/gear_bodies.py) can rebuild the edited rotors, recover initial positions and velocities, regenerate the scores and expose equilibrium positions and force labels to ASE.

The 2,929 constructed proposals correspond to 2,814 distinct body cuts. Branches share ancestors. The same gear can occur at different loads and step sizes. Hold out whole families before evaluating transfer. Keep answer fields and the stored result JSON out of model inputs. A predicted spring score, an equilibrium at a clamp, a completed rigid launch and a validated physical device are different levels of evidence.

The calculations derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We removed surface rows and internal sites, added hydrogen caps, simulated rigid motion and calculated static responses with the AIREBO model. Keep [the original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv) · [Measurement conditions](provenance/compliance-rules.json)
