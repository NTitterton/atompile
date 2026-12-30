# AtomPile Rim Histories

**Public practice data, work in progress.** A pulse of torque left these carbon gears in a new shape B after the load was removed. A was the initial unloaded shape. Can the gear go back? Test a sequence of reverse and forward pulses. Compare two sampled energy paths between the same endpoints.

[Follow one push in Python](https://github.com/NTitterton/atompile/blob/main/docs/rim-histories.md) · [Reversal measurements](provenance/rim-reversal.json) · [Path measurements](provenance/shape-change.json) · [Earlier releases including the ordinary returns](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-responses)

**None of the 17 first reversals recovered A.** All 124 unloaded measurements in the follow-ups matched B. In 14 of the first reversals, the loaded shape projected past A on the line from A to B. The full atomic positions show why this single coordinate is insufficient. In the separate path experiment the bent path reduced the highest sampled internal energy for all 15 resolved comparisons. Two histories missed the force tolerance.

{{COUNTS}}

## Read a pulse sequence

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "pulses", revision="rim-histories",
                    split="branches", streaming=True)
for row in rows:
    if row["history"] == "direct.fixed.240317.0420.D.0.1000" and row["arm"] == "cycle":
        print(row["index"], row["torque_pN_nm"], row["status"])
```

## Tables

- `trials` links 17 histories to six drawings in `rotors`. `rules` gives the source manifest digest, recovery measurements, schedule and tolerances. The 51 points in `states/origin` repeat A, the positive push and B from the earlier release. These have 42 unique digests.
- Read `pulses` by history, arm and index. Each arm starts from B. Within an arm, the previous state supplies the next starting point. `states/pulse` stores the measured positions and forces. An early stop can have a pulse row without an atomic state.
- Read `samples` and the matching `states` by history, split and index. Both paths go from A to B and use 65 points when complete. The `straight` path linearly interpolates all Cartesian coordinates. The `bent` path goes through seven relaxed knots at prescribed progress. Samples are separate energy evaluations. Their index does not denote elapsed time.
- Coordinates are in Å, bare internal forces in eV/Å, energies in eV and nominal torque in pN nm. Internal and forward differences refer to A. Reverse and opposite differences refer to B. The external fields enter only the latter three differences. The forces in the state tables exclude the imposed field and the support reactions.

This is a selected subset of shape changes. It cannot estimate how often gears change shape. Group `drawing` and `carbon_sha256` across releases before any split. Neighboring samples, the two paths and different pushes on the same gear are dependent. These zero-temperature, constrained force-field tests do not measure lifetimes, switching rates or stability in an operating device.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
