# Can the same gear recover two ways?

A compliant gear has to twist far enough to work, stay below its upper limit and return when unloaded. In [Service Loads](service-loads.md) one irregular drawing twisted within the target band in every test. One push left a hydrogen 0.223 Å from its starting position and the gear in a lower energy state.

**Prepare the gear** with that one push and take the released state as a new reference. Or **edit the drawing** before its first use, exchanging equal-length carbon chains within the holes. Each alternative has a mass of 130,736.706 Da including the driver. The two approaches ask different things of the gear. Preparation accepts one irreversible shift. An edit must work from its own initial relaxation.

## Inspect the proposed repair

Get the [public gear-recovery tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-recovery) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py gear-recovery
```

The [trained designers](return-exchange.md#which-edits-did-the-models-choose) all chose index 63. Two of the three self-play seeds chose it directly. The other policies used their tie rules. A policy nominates one of the 88 admissible trades without measuring the new gear. Chain IDs refer to sites in the original uncut carbon lattice.

```python
import json
from pathlib import Path
from atompile import gear_recovery as g

pin = json.loads(Path("reports/gear-recovery-dataset.json").read_bytes())["sha256"]
db = g.evidence("artifacts/experiments/gear-recovery", sha256=pin)
repair = next(t for t in g.trades(db) if "league" in t["submitted"])
print(repair["move"], repair["cut"], repair["fill"])
print(repair["submitted"], repair["reversed"])
```

The cut begins at site 2522 and the fill at 2920. Each chain has eight carbons. In the edited gear as in the original, 7,310 carbon sites and 3,584 hydrogens make up the follower. Each drawing has 12,828 carbon–carbon bonds and 3,584 carbon–hydrogen bonds. Atom indices in the relaxed state tables use the finished drawing's order. Do not use the lattice IDs as row offsets.

## Regrade the returns

The reader needs `plans/settings` and `trades/screen` for the proposals. Add all four splits of `trials` and `loads` for the scores. These checks work without the coordinate arrays or the model. They recompute the physical votes, original results, preparation, screen and final shortlist.

```python
grades = g.grade(db)
print(grades["prepared"]["results"]["primary"]["changes"])
print(grades["screen"]["counts"])
print(grades["repaired"]["methods"]["league"])
for option, row in grades["repaired"]["bodies"].items():
    print(option, row["assessment"]["passed"], row["assessment"]["lost"])
```

* **Untreated** repeats 96 measurements already in [Rim Limits](rim-limits.md). The primary gear started at 23 passes in 24 attempts. Three controls give context at different masses and with a regular cut.
* **Prepared** uses the [previous release](prepared-gears.md) after −1,265 pN nm on sectors 0 and 4. All 24 trials for a given gear start from that one prepared reference. A preparation counts as an extra physical cycle.
* **Screen** gives every edit the single push the primary gear missed. This first test produces a table of 88 outcomes. It is separate from the decisions made before loading.
* **Repaired** tests every distinct original choice, regardless of its screen result. Up to three additional edits can advance on the basis of the screen. Keep those separate when grading a model's first choice. The high-load panel repeats the screened cycle.

## Measure how far each atom moved

Add `rotors/geometry` and the required `states` split. The trial's `first_state` and `saved` columns give its contiguous slice. The reader verifies atom order, forces, motion relative to the referenced state and the energy change. For an unresolved attempt inspect `record_json` in the trial row. A failed calculation has no fabricated coordinates.

```python
import numpy as np

trial = next(t for t in g.trials(db, "screen") if t["gear"] == repair["gear"])
for point in g.points(db, trial):
    movement = np.linalg.norm(point.data[:, :3] - point.origin[:, :3], axis=1)
    print(point.step, int(movement.argmax()), float(movement.max()), "Å")
```

Each array has six columns, with Cartesian coordinates in Å followed by internal force components in eV/Å. The hub constraint and applied torque remain separate. `point.ase()` creates an ASE structure with the measured energy, forces, masses and hub mask.

Each signed test is an independent relaxation. The measurements can distinguish a reversible twist from a shift in the reference structure under the specified simulator. They leave open what happens after repeated operation, while turning or at finite temperature.
