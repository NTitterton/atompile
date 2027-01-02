# AtomPile Released Shapes

**Work in progress.** Do two ways of relaxing the same rotor end in the same geometry? Compare the [isolated control](provenance/close-carbons.json) with the [release from contact](provenance/released-rims.json). The smaller gear and external load are absent in both final calculations. Use [the Python examples](https://github.com/NTitterton/atompile/blob/main/docs/released-shapes.md#follow-two-carbon-sites) to follow one site at a time.

Six of 18 releases returned within 0.01 Å at every site and 0.0001 eV in potential energy. At pose `157-m` all six gears instead settled more than 0.42 Å away at one site and at least 0.103 eV lower in energy. These comparisons cover selected local stationary states under AIREBO at zero temperature.

```python
from collections import Counter
from datasets import load_dataset

trials = load_dataset(
    "nicktitterton/atompile", "trials", revision="released-shapes",
    split="release", streaming=True,
)
print(Counter((row["index"], row["status"]) for row in trials))
```

## Evidence

Join the trial `key` to `starts / loaded` and `states / released`. Join its `drawing` to `rotors / geometry` by `id` and `states / isolated` by `key`. Each local atomic index starts at zero within that rotor. Coordinates are in Å, internal forces in eV/Å, potential energies in eV and shaft torques in pN nm. Only central carbon sites are clamped. The start retains the loaded distortion after removing rigid motion. A missing release has no corresponding row of atoms.

The `pairs` table records close carbon pairs on the follower for the 384 requests in [Held Shapes](https://huggingface.co/datasets/nicktitterton/atompile/tree/held-shapes). The three lists are parallel. They give the two sites and distance in Å. Null counts distinguish the two missing endpoints. Close sites alone cannot establish that a bond formed.

Each release starts from a previously measured configuration. Poses were chosen after observing the close pairs. All six wheels have the same shaft location and the same negative load in the parent calculation. Compare like inputs. Keep related designs and poses on the same side of a split. Repeated calculations on one Spark check reproducibility. These are local stationary states in a zero-temperature AIREBO simulation. A different final geometry cannot by itself prove damage or irreversible motion.

## Tables

{{COUNTS}}

## Credits

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). New cuts at the teeth and core include added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
