# AtomPile Prepared Contacts

**Research edition, work in progress.** How much of a drop in contact force comes from the tooth shape changing even before two gears meet? Compare two methods of preparing the same machines. Keep the same atom identifiers, shaft angles and clamped hub sites.

[How to use the reader](https://github.com/NTitterton/atompile/blob/main/docs/contact-preparation.md#follow-the-same-sites-on-both-paths) · [Preparation rules](provenance/rules-contact-preparation.json) · [Separated gears](provenance/separated-gears.json) · [Frozen force report](provenance/contact-preparation.json) · [Endpoint report](provenance/prepared-holds.json)

| State | Starting shape | Contact treatment | Where to find positions and forces |
| --- | --- | --- | --- |
| A | Drawing | Frozen | Peak Contacts, initial |
| B | Each gear relaxed in isolation | Frozen | Here, frozen |
| C | Drawing | Only hubs clamped | Peak Contacts, relaxed |
| D | Each gear relaxed in isolation | Only hubs clamped | Here, relaxed |

We replay 256 pairs of angles and interior designs from [Peak Contacts](https://huggingface.co/datasets/nicktitterton/atompile/tree/peak-contacts). B passed the checks in 238 cases. In the other 18, the gears would have come too close at the old angles. Among the 211 complete triples, look at Move 42 held at its own peaks from the midpoint setting. For those 28 cases, the mean support loads were 5.258, 0.250 and 0.154 nN for A, B and C respectively. The change in starting shape accounted for most of that drop. This fixed-angle result says nothing about the peak angles a moving pair with the new geometry would reach.

For the 64 Move 42 poses at its own peaks, three initial gaps were too small to start D. All 61 remaining endpoints passed the checks. There were **55 pairs of usable endpoints C and D**. Every atom agreed within 0.001 Å in 42 pairs. The largest position difference was 0.427 Å. The largest absolute change in support load was 0.0187 nN. Missing poses have no imputed result.

A [separate moving test](https://github.com/NTitterton/atompile/blob/main/docs/prepared-launch.md) investigates how much these shapes change startup. The fixed-angle tables alone cannot tell us whether the gears will stay engaged.

## Read the force comparison alone

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "comparisons",
                    revision="prepared-contacts", split="practice", streaming=True)
case = next(row for row in rows if row["matched_CD"])
print(case["id"], case["drawing"], case["alignment"])
print(case["A_nN"], case["B_nN"], case["C_nN"], case["D_nN"])
print(case["max_shift_A"], case["same"])
```

{{COUNTS}}

## Interpret a missing value

- The `source` identifies the rigid launch. The `drawing` identifies the gear placed at its peak angles. Keep the two together when you report a force. Join on `id`, including across editions. Each `peak_id` appears with two different interiors.
- Missing B and C values remain null. Use `matched_ABC` for force differences on the three common poses. A false `D_scheduled` means the case falls outside the 64 Move 42 comparisons. A scheduled case without a usable B has `D_attempted` false. The endpoint may be absent if the solver stopped or flagged even when the coordinates exist.
- `matched_CD` requires both C and D to pass. Only then does `same` test whether **every site** is within 0.001 Å of its counterpart. `max_shift_A` is the largest difference in the laboratory frame, without realignment. See the reason lists and saved optimizer records before interpreting a change in rank.
- Use `frozen_row` or `relaxed_row` to locate the stored state in its own split. Both store positions in Å, internal forces in eV/Å and total potential energy in eV. The state digest covers little-endian float64 x, y, z, fx, fy, fz per site, driver first. The `rotors` table gives local coordinates, atom identities, original bonds and hub sites. The `isolated` table stores the reference pairs with shaft spacings of 150 and 200 Å. Subtract the separation along x from the isolated follower before rotation.
- All measurements use nonperiodic LAMMPS AIREBO calculations with fixed hub carbons. This is a small family of related poses. Group entire designs when splitting data. A minimization can find different local minima. It cannot determine durability or validate unassisted motion.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). The interior edits create new surfaces and hydrogen terminations. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
