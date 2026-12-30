# AtomPile Repeated Loads

**Public practice data, work in progress.** A gear can spring back after a single push but shift when the load changes. Try the same 24 signed torques in two orders. Track whether a recovered state stays close to the start of each cycle and to the beginning of the full path.

[Reader examples](https://github.com/NTitterton/atompile/blob/main/docs/repeated-loads.md) · [Path rules](provenance/rules-load-sequences.json) · [All 288 decisions](provenance/load-sequences.json) · [Independent repair checks](provenance/steady-patch.json)

Starting from a prepared state, the 96% irregular gear passed all 48 scored steps with one extra preparation cycle per path. Without preparation it passed 46 steps against the preceding state, but only 23 against both references. The solid interior with trimmed teeth also passed all 48 steps. The same-mass trained edit passed 15. Keep all stops and unrun steps in the denominator. These paths test short sequences of static loads.

{{COUNTS}}

## Compare local and cumulative return

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "cycles", revision="repeated-loads",
                    split="descending", streaming=True)
for row in rows:
    if row["role"] in ("untreated", "prepared"):
        print(row["role"], row["index"], row["return_A"], row["drift_A"], row["passed"])
```

The untreated and prepared roles refer to the same carbon sites. Preparation uses one real extra negative 1,265 pN nm pulse on sectors 0 and 4 before each path starts. Both orders include that load as a scored test. Keep this cost visible. A null measurement after an unresolved release does not imply that the gear returned. The archive keeps every later requested step as a failure.

The separate steady split contains 96 independent tests on four other repairs chosen after one known push each. The loads table tracks the local patch before, during and after each test. The ten drawings include the S8 driver. State arrays follow an isolated H16 follower and contain atomic coordinates in Å and forces in eV/Å. Pair mass includes both gears in millidaltons.

Group shared shapes and their predecessors together for reuse. Keep screening, prepared and unprepared paths linked to the earlier Gear Recovery experiments. There is no hidden split here. Repeated AIREBO relaxations are a simulation test of reversible deformation. They cannot establish fatigue life, thermal stability or performance in motion.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
