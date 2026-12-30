# AtomPile Gear Service

**Work in progress. Public practice data.** Find the lightest gear that passes every signed push, release and launch. Eighteen diamondoid followers share one driver. The archive contains 5,120 launches, 144 static load cases and the atom positions and forces for the six new tooth and body combinations. The 54-row scores table is enough to try a mass budget.

[Reader and verification](https://github.com/NTitterton/atompile/blob/main/docs/gear-service.md) · [Crossover design](https://github.com/NTitterton/atompile/blob/main/docs/crossed-gears.md) · [Joint results](provenance/crossed-gears.json) · [Parent measurements](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-limits)

At a 126,000 Da limit, the original Free 92 with 963 teeth was the lightest pair to qualify at prescribed speed (125,077.509 Da). Free 92 with uniform 451 teeth raised the minimum mean output torque from 1,015.41 to 1,016.60 pN nm and added 416.608 Da. All 64 speed launches passed on both. No drawing qualified for every steady torque start. Moving the indexed pattern between interiors gained one pass on Ring 94 but cost three on Free 92.

{{COUNTS}}

## Choose a motor

```python
from datasets import load_dataset

scores = load_dataset("nicktitterton/atompile", "scores", revision="gear-service",
                      split="middle", streaming=True)
for r in scores:
    if r["drive"] == "speed" and r["qualifies"] and r["mass_mDa"] <= 129_000_000:
        print(r["gear"], r["mass_mDa"] / 1000, r["floor_pN_nm"])
```

A qualifying service passes every required start at both 5 and 1.25 fs plus the eight static checks on the exact drawing. The score takes the lowest mean torque across those launches. The separate diagnostic mean assigns zero to failed starts. An empty budget can be the right answer.

The twelve profile 963 parents and the six crossed gears use 1,070 pN nm. The lower split repeats two of the same drawings at 925 pN nm. Keep related drawings, starts and load variants together. Prior searches used these families. The splits describe the physical comparison and provide no hidden evaluation.

Static records describe an isolated follower pushed on two opposite sectors and released. Motion records use a different, rigid model of two gears starting from the original coordinates. No test demonstrates sustained operation of a flexible pair or a fabricated machine. The earlier parent endpoints are in Rim Limits. This edition includes their signed outcomes without duplicating those large arrays.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
