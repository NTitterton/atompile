# AtomPile Peak Contacts

**Public research edition, work in progress.** Freeze the shafts at the instant a moving rigid gear puts the largest force on its support. Remove all velocities. Let the teeth and internal supports flex. How much load remains?

The 128 rigid peaks cover two follower designs, 16 starting positions, two directions and two starting alignments. Both interiors get every pose. This gives **256 static holds**, including starts that failed in motion. At the initial and relaxed poses the data provide atom identities, coordinates, AIREBO energies and all force components. Five attempts stopped early, so only the initial measurements exist for them. There are 7,543,672 atom records.

[Study and Python examples](https://github.com/NTitterton/atompile/blob/main/docs/peak-contacts.md) · [Rigid launches](provenance/angle-tolerance.json) · [Static protocol](provenance/rules-peak-contacts.json) · [Peak angles](provenance/peak-contact-plan.json) · [Results](provenance/peak-contacts.json)

Across the 26 comparable starts for Move 42, changing from the unloaded alignment to the midpoint reduced the mean rigid peak from 5.935 to 5.204 nN. After letting both gears settle at their respective peak angles the means were 0.130 and 0.175 nN. Six pairs with large rigid peaks could not be compared. The completed and flagged endpoints remain available. In total, 227 holds passed the checks.

## Compare a pair of interiors

```python
from datasets import load_dataset

trials = load_dataset("nicktitterton/atompile", "contacts",
                      revision="peak-contacts", split="practice", streaming=True)
it = iter(trials)
light, regular = next(it), next(it)
assert light["peak_id"] == regular["peak_id"]
for case in (light, regular):
    print(case["drawing"], case["rigid_nN"], case["held_nN"], case["flags"])
```

{{COUNTS}}

## How to read a hold

- The `source` identifies the follower in the moving launch. The `drawing` identifies the follower that flexed. Compare rows with the same `peak_id` to study the effect of substituting the interior at a fixed pose. To study the difference between the two starting alignments, use rows with `source == drawing` and pair by drawing, position and direction. The peak times and angles can differ in this second comparison.
- A null `held_nN` means the attempt failed one or more checks. The `flags` and `measurement_json` fields keep these failures visible. Use `valid` before including a value in a force comparison. A stopped attempt lacks a relaxed state and a `relaxed_row`. All other endpoints, including flagged ones, retain coordinates and forces. Join the `states` splits on `id`.
- `rotors` gives local positions in Å, atomic numbers, zero-based bonds and clamped carbon indices. Both `states` splits use laboratory axes. Each assembly begins with all 4,518 atoms of the S8 driver, followed by 10,127 atoms of Move 42 or 10,596 of Ring 94. Energies are in eV and forces in eV/Å. Hub forces include the internal response at clamped sites. The state digest is SHA-256 of little-endian binary64 x, y, z, fx, fy, fz in that order per atom.
- A fresh single-point calculation checks each state using the pinned, nonperiodic LAMMPS AIREBO engine. The released states are related configurations of two machines. Treating individual sites or nearby angles as independent examples can give an overly optimistic evaluation. A static force after relaxation cannot establish the maximum impact force of a moving flexible gear, its lifetime or experimental feasibility.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). The interior edits create new surfaces and hydrogen terminations. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
