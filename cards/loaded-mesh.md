# AtomPile Loaded Mesh

What happens to the input torque when the teeth of two gears can bend against each other? Start from a rigid seat, reconstruct all sites, compare the final forces about each shaft or read both measurements for a matched pair of drawings.

[Use the data](https://github.com/NTitterton/atompile/blob/main/docs/loaded-mesh.md#read-an-atomic-state) · [Read the solver](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/loaded_pair.py) · [Repeat the comparison](https://github.com/NTitterton/atompile/blob/main/src/atompile/mesh_results.py)

**Public practice measurements.** Two equal-mass sixteen-tooth followers mesh with the same eight-tooth input. One follower repeats the same surface cut on all teeth. The other uses different cuts around the rim, chosen from the same set of four. Both designs were selected for low RMS input torque error on a rigid grid. Each of the 256 input angles and both directions of the 925 pN nm output load are included on both machines. The calibration point uses another drawing with a solid interior.

The indexed drawing gave more usable poses (315 vs 281 of 512). On the 275 matching poses its RMS input torque error after relaxation was 144.46 pN nm, 19.83% higher than the repeated tooth at 120.55. The rigid ranking had already changed on this subset. Neither drawing earned a complete comparison. Excluding every case with an extra carbon neighbor inside the outer cutoff left no usable pairs. The 1,017 available endpoint states include failures and unresolved measurements.

{{COUNTS}}

## Compare one starting seat with the relaxed state

```python
from datasets import load_dataset

data = load_dataset("nicktitterton/atompile", "measurements", split="practice",
                    revision="loaded-mesh", streaming=True)
for r in data.take(4):
    print(r["key"], r["turn"], r["load_pN_nm"], r["status"],
          r["initial_input_pN_nm"], r["final_input_pN_nm"], r["ideal_pN_nm"])
```

## Read the tables together

* `task` stores both the registered conditions and the measured results. Withhold `results_json` and all dependent labels for prediction. Neighboring angles and related designs are strongly correlated. Keep whole drawings and all repeats together when splitting. The [rigid scans](https://github.com/NTitterton/atompile/blob/main/reports/tooth-scan.json) and [compressed measurements](https://github.com/NTitterton/atompile/blob/main/reports/tooth-scan.json.gz) use the same drawings.
* `rotors` stores four local drawings. The input is S8. The original H16 with cut 963 is the calibration follower. The two lighter H16 variants are identified by their sixteen cut digits. Bond endpoints and support indices start at zero within each rotor. Clamp only carbons within 10 Å of a shaft and let the output hub rotate about its axis.
* `measurements` stores a request even without an endpoint. The driver angle in pitches is `turn`. Follower lag is in output pitches. All torques are in pN nm. Ideal input is half the signed output load. Support is in nN and `gap` is a dimensionless nearest-contact ratio. Read `status` and `flags` before using any result. `measurement_json` includes the full solver diagnostics and `audit_json` the separate energy differences.
* `states` stores the final positions in Å and internal forces in eV/Å, excluding externally applied loads. `energy_eV` is the internal potential energy. Join on the same split and key or use `offset` in the matching split. Missing state rows have a null offset on the measurement. The input sites come first. Keep all 4,518 on the driver and 9,362 on the practice follower in their original order. The calibration follower has 11,274 sites.
* The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/loaded_gears.py) verifies the interleaved position and force values, recovers the seat and checks both moments, the anchor positions and the contact geometry. No model or simulation program is needed for that check.

These are independent local relaxations with AIREBO and open boundaries. An endpoint can fail the tests even when coordinates are available. An extra carbon neighbor inside an outer cutoff does not establish bond formation. The results leave efficiency, thermal stability, wear, fabrication and performance in motion open.

The drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We edited individual teeth and interiors, then capped cut bonds with hydrogen. Keep [the original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv) · [Comparison rules](provenance/rules-loaded-mesh.json) · [Selection rules](provenance/rules-mixed-teeth.json)
