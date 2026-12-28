# AtomPile Two Drives

Can the same hydrocarbon transmission start from rest and from motion with either a speed controller or a constant input torque? Each installation brings its own alignment errors, load, target period, initial tooth and contact diameter. The driver and follower must keep the same teeth and mount across eight starts. A failure to engage counts as a failure.

[Search and test design](https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md) · [Rebuild the release](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/pack_drives.py) · [Source code](https://github.com/NTitterton/atompile)

{{COUNTS}}

## Find a machine

- `panels` has one row for each physical design and installation. The `build` fields use **row masks**, in S8 driver and H16 follower order, followed by the span and axial position in Å and the tooth register. The installation stores a starting tooth and five normalized errors in [Rivals order](provenance/rivals.json). `id` gives the stage and installation index. For the main test, take only IDs beginning with `test.`.
- Join `measurements` to `panels` on **id and candidate**. Each group has two drives crossed with four starts. The measured span, axial position and clock include the error and initial tooth. Times use ps, torque uses pN nm, reaction force uses nN, work uses eV and `min_r_over_sigma` measures the closest approach in pair contact diameters. Blank readings include tests that could not seat. `admissible` and `failures` record the decision. An early stop earns zero credit.
- Join `members` on **stage and candidate** for the search slot and original lineage. Repeated designs share measurements. A candidate number is local to a stage. `receipts` stores bounded, compressed scalar records for recreating every comparison. Full trajectories are omitted.
- `geometry` contains the two aligned, intact `rotors` and the `masks` they can use. There is a row for every ten-bit number. A rejected mask has an explanation. An equivalent mask points to the smallest `canonical` number. Only the canonical rows include atom changes. A non-null `legacy_id` maps a shape to the original model menu.

## Rebuild a gear with the AtomPile reader

This example uses the H16 cut that GPT-OSS called 059. Its row mask is **963**. Use a canonical mask, with zero for the intact rotor.

```python
from datasets import load_dataset
from atompile.tooth_masks import rebuild

def read(name):
    return load_dataset("nicktitterton/atompile", name, revision="two-drives",
                        split="geometry", streaming=True)

gear = next(x for x in read("rotors") if x["rotor"] == "H16")
cut = next(x for x in read("masks")
           if x["rotor"] == "H16" and x["mask"] == 963)
z, xyz, edges = rebuild(gear, cut)
print(len(z), len(edges), len(cut["removed"]), len(cut["caps"]))
```

All indices are zero-based. Delete `removed` from the chosen rotor's atomic numbers and positions. Each pair in `caps` gives an original retained carbon index and the original carbon across the severed bond. Append one H at 1.095 Å from the retained site toward the deleted site. Retain the original bond order, remap endpoints and append cap bonds in listed order. The [NumPy implementation](https://github.com/NTitterton/atompile/blob/main/src/atompile/tooth_masks.py) checks the resulting graph sizes, degrees, radius and inertia.

## Which records can be combined?

The `train` split starts with 24 final machines from two GPT-OSS-120B self-play runs. A subsequent CPU search changes one rotor with an additional cut (New), reuses the original menu (Catalog) or keeps both cuts (Mount). Each gets the same number of proposed mountings. GPT-OSS did not propose the additional shapes. Use `validation` for selection and keep `test` untouched when developing a policy. The refinement and longer-duration checks repeat errors from the main test. The three searches share starting machines and many of the same parts. Keep all outcomes from one installation together.

At fixed speed, passing earns brake work divided by supplied energy. At constant torque it earns brake work divided by ideal brake work at the target speed, capped at one. Neither measure includes electrical or internal material losses. The primary comparison counts installations passing all eight starts. Individual atoms cannot move relative to their rigid rotor. Passing the contact simulation does not show that the gear can be fabricated or run in a physical device.

The drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Source files are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). Changes include aligning coordinates, removing sites, capping bonds, mounting the gears and simulating launches. Retain the [source license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
