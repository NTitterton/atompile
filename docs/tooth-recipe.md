# From 16 digits to 9,362 atoms

In the [inspection game](one-inspection.md), a drawing looks like `2223302001332302`. The digit at each of the 16 teeth selects one of four equal-mass cuts. All four choices act on the same stock H16. A separate cut through the body is common to every design here.

The [28,401 byte recipe](../reports/tooth-recipe.json) and a 2,019,467 byte download from [Gear Bodies](gear-bodies.md) are enough to reconstruct a follower. The [reader](../src/atompile/tooth_recipe.py) uses NumPy. It preserves the order of atoms, hydrogen caps and bonds so that you can compare the result directly with the original builder.

## Reconstruct one design

Run from the checkout root with the project environment. The download uses the existing public Gear Bodies revision. Only the two stock parts in its rotor table are needed.

```python
from pathlib import Path
import numpy as np
from atompile import tables, tooth_recipe
from atompile.snapshot import Snapshot

root = Path("artifacts/tooth-example")
key = "gear-bodies"
receipt = tables.obtain(key, tables=[("rotors", "geometry")], out=root, limit_mb=4)
db = Snapshot(root / key, sha256=receipt["manifest"])
gears = tooth_recipe.from_tables(db)

word = "2223302001332302"
wheel = gears.follower(word)
print(wheel.numbers.shape, wheel.xyz.shape, wheel.bonds.shape)
assert wheel.signature() == gears.references[word]
assert wheel.mass_mDa + gears.driver.mass_mDa == 115570736
path = Path("artifacts") / (word + ".npz")
with path.open("xb") as stream:
    np.savez(stream, atomic_numbers=wheel.numbers, positions_angstrom=wheel.xyz,
             bond_index=wheel.bonds)
```

The three arrays have shapes `(9362,)`, `(9362, 3)` and `(13789, 2)`. Positions are in the follower’s local frame, in ångströms. The last array gives zero-based pairs of bonded atoms. The input shaft is the local z axis of `gears.driver`. These separate parts still need a mounting, an opening and a release angle before running a drive.

## How the cuts work

| Digit | Tooth mask | Row left out of the common tooth edit |
| ---: | ---: | --- |
| 0 | 451 | lower+ |
| 1 | 707 | lower− |
| 2 | 835 | upper+ |
| 3 | 899 | upper− |

Each of the 64 tooth options lists 24 carbon sites in the **original** H16. Select one list per tooth. Remove those 384 sites and the hydrogens attached to them. Cap the remaining open bonds with hydrogens placed 1.095 Å from the retained carbon in the former bond direction. Then remap the 1,744 original carbon IDs for the central body to the new order, and repeat the deletion and capping step. Both cuts use increasing original site order and sorted pairs of retained and removed endpoints.

The final gear has four neighbors at each carbon and one at each hydrogen. The original S8 graph lists three neighbors for 864 carbons. The reader checks its exact identity and leaves those edges alone. A neighbor count does not determine bond order.

To inspect the checks, run `gears.verify()`. It must return 133. This covers four uniform teeth patterns, the repeating pattern `0123012301230123`, 32 inspection drafts and all 48 replacements on each of the first two drafts. Each digest includes the element order, every double-precision coordinate and every bond endpoint. On the Spark the two recipe builds matched, and all 133 reconstructions from the anonymous download agreed byte for byte with the original construction. Sixteen additional random designs from seed 145553 also matched. The controls do not establish a motion score or validate arbitrary new designs under a physical load.

Run `python scripts/workshop/tooth_recipe.py verify` to regenerate the reference signatures with the original [pattern builder](../src/nanollm/workshop/mixed_teeth.py) after [building the reference parts](../AGENTS.md#checks). The stock S8 and H16 are by Tom Moore. See the [original drawings](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) and [license](../third_party/Diamond_Machine_Parts.LICENSE).
