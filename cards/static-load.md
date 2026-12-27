# AtomPile Static Load

A starting gear angle can look correct in a rigid simulation even when the teeth exert large unbalanced forces on the shaft. This release pairs the same assembly before and after minimization with one shaft free to turn against a signed torque. There are **{{VECTORS}} measured force vectors** in the test panel. The [static load guide](https://github.com/NTitterton/atompile/blob/main/docs/static-load.md) explains the acceptance tests.

{{COUNTS}}

{{REPAIRS}}

## Read one pair

```python
from datasets import load_dataset
import numpy as np

def rows(name):
    return load_dataset("nicktitterton/atompile", name, revision="static-load",
                        split="test", streaming=True)

for trial, atoms in zip(rows("trials"), rows("atoms"), strict=True):
    assert trial["id"] == atoms["id"]
    if trial["status"] == "measured":
        numbers = np.array(atoms["numbers"])
        x0 = np.array(atoms["start"]).reshape(-1, 3)
        x1 = np.array(atoms["loaded"]).reshape(-1, 3)
        f1 = np.array(atoms["final_force"]).reshape(-1, 3)
        split = atoms["split_site"]
        print(trial["torque_pn_nm"], trial["passed"], f1[split:].sum(axis=0))
        break
```

Each table has one row per measurement attempt. Join on the same split and `id`. The diagnostic split is the single pilot. The test split includes the eight primary installations and two wider supports. Identical machines across methods share a measurement. The `designs` column identifies their roles and [the schedule](provenance/schedule.json) records their installation indices. Never split the two endpoints, the restored gear teeth or repeated signs as independent observations.

- **Trials** identify tooth cuts, actual spacing and axial offset in Å, register before rotating the start tooth, load, core radius, checks and measurements. The receipt includes the full solver and contact diagnostics. A failure to engage has no atomic fields. An excluded initial contact keeps only its opening geometry. Measured rows can still fail.
- **Atoms** lists the input sites first, then output sites beginning at `split_site`. Bonds are flattened zero-based pairs from the drawing. `core` marks constrained atoms. The output core can rotate. `start` and `loaded` store flattened xyz positions in Å. `force` and `final_force` store eV/Å in the same order. Both include reactions at the constrained atoms.
- Reshape `history` to six columns for field energy in eV, follower core rotation in radians, energy minus external work in eV, free force norm in eV/Å and two axial moments in pN nm on the entire output and its core. The optimizer may reject a trial step. Use the row of least loaded potential. Reshape `probe` to two rows for negative then positive angle displacements, energy in eV followed by the axial moment in pN nm.

See [settings](provenance/settings.json), [results](provenance/results.json) and [independent replay](provenance/check.json). LAMMPS evaluated the AIREBO field at zero temperature. These local static checks cannot establish stability through a full rotation, work efficiency or manufacturability.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). These simulations use edited and hydrogen-capped versions. Preserve the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
