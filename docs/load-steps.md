# What if we approach the load in steps?

Removing [chain 15 from Move 42](four-cuts.md#did-any-nominated-wheel-qualify) leaves a pair that weighs 122,196.375 Da. Seven signed loads passed. The positive 3–7 load reached a point where the minimizer found bad local curvature. The forces were still too large to interpret the twist. A different wheel stopped on a displacement or coordinate check.

These observations motivated this [follow-up](../configs/load-steps.json). The original Four Cuts scores stay fixed. We ask whether the same physical test can be completed by changing how we approach the load.

## Which wheels?

| Follower | Why include it? |
| --- | --- |
| Move 42 | All eight static signs passed after one jump to full load. |
| Chain 15 removed | **Primary.** Does the 3–7 positive load resolve without losing another pass? |
| Chains 9, 10, 15 and 19 removed | The self-play choice returned after every load and missed both 2–6 twist limits. |
| Chains 4, 7, 14 and 15 removed | The base model’s 2–6 positive load stopped before release. |

This is a deliberate selection from known outcomes. Passing on chain 15 would still miss the mass goal by 196.375 Da. A different loading path can also lead to a different local minimum.

## Two schedules

Begin from the same relaxed, unloaded drawing for every sign. Fix the hub, force directions, sector shares, potential and convergence checks as in [Four Cuts](four-cuts.md#repeat-the-signed-tests). Start each minimization from the previous endpoint. Apply the sign to every torque in the schedule.

* **Two steps** use 535 and 1,070 pN nm.
* **Five steps** use 215, 430, 640, 855 and 1,070 pN nm, rounding the intervening levels to the nearest five.

We require a resolved, undamaged state after each increment. An unresolved, damaged or stopped point ends that attempt. Keep the sign in the score. At full load measure the twist relative to the original unloaded drawing. Apply the 20 to 40 millidegree band only there. Release directly to zero, then check the displacement of every atom and the energy relative to the same original state. The recorded work at full load is the final force pattern dotted with the total displacement. It is not an integral along the loading path.

The primary wheel must pass all eight signs under both schedules. Compare each gear with its single-jump measurements. Keep missing results visible. A repeat reverses the order of gears, schedules, diameters and signs, preserving the increasing load within each attempt. Compare the state digests and grades. These are static calculations. They say nothing about the time a real motor would need to reach that torque.

## Did smaller increments rescue a wheel?

**No signed pass changed in 64 comparisons.** With either schedule Move 42 was the only wheel to pass all eight loads. An unresolved state earns zero. It cannot tell us whether the wheel would have twisted within range.

| Removed paths from Move 42 | One jump | Two steps | Five steps | Returns after two / five |
| --- | ---: | ---: | ---: | ---: |
| None | 8 | 8 | 8 | 8 / 8 |
| 15 | 7 | 7 | 7 | 7 / 7 |
| 9, 10, 15, 19 | 6 | 6 | 6 | 8 / 8 |
| 4, 7, 14, 15 | 4 | 4 | 4 | 6 / 6 |

The positive 3–7 load on **chain 15** reached 30.900 millidegrees at 855 pN nm on the five-step path. Both schedules left the full-load result unresolved. The primary wheel still lacks an eighth valid comparison.

The **self-play selection** fully returned in every case. Its largest twist was 40.3064 millidegrees on each schedule, just beyond the upper limit of 40. Across the four wheels, the 59 signed endpoints comparable to a one-jump reading changed by less than 0.000085 millidegrees each.

### What did the stopped test reveal?

On **4, 7, 14 and 15**, the positive 2–6 load previously stopped. Both stepped paths reached full load and gave 48.602 millidegrees. After release the largest residual displacement was 0.1686 Å. Energy was 0.01837 eV below the original unloaded reference. Neither release met the return limits. The pass count alone hides this behavior.

The positive 3–7 load on that same wheel reached 56.979 millidegrees in two steps and also missed the return limits. With five steps it stopped at 430 pN nm. Using more increments cannot guarantee convergence or the same endpoint.

The Spark repeated all **290 states** in reverse trial order. The [scores and intermediate readings](../reports/load-steps.json) and [state records](../reports/load-steps.json.gz) retain the attempts that ended early. The two schedules use familiar wheels and identical initial states. Neither is a new design trial.

## Did three releases reach one shape?

For the wheel missing chains 4, 7, 14 and 15, three paths left a maximum shift of 0.1686 Å and a drop of about 0.01837 eV. These are the positive 2–6 test under both schedules and the positive 3–7 test in two steps. The same maximum could come from three different atoms. Matching energies alone cannot resolve that.

The [comparison](../configs/released-shape.json) uses these known exceptions. Rerun each load increment, comparing every saved digest with the original calculation. Include the two negative two-step tests as controls. Use the same 10,095 atoms, same hub and same coordinate system throughout. In particular, do not fit rotations to the released wheels.

We count a shared endpoint if each pair of missed returns agrees within **0.00001 Å at every atom**, each miss differs from the starting shape by more than that on at least one atom, and both controls return within that tolerance. This tolerance exceeds the largest shift in the previously successful returns on this drawing. It is a numerical comparison for this simulator. It is far smaller than the precision available for a physical device.

For a second view, count which atoms moved at least 0.01, 0.05 and 0.1 Å and how many connect through bonds between displaced sites. These thresholds describe the extent of the motion. They do not define damage. Agreement on a shape does not prove a unique minimum or explain the path between the shapes.

### What did the atom positions show?

**All three positive paths reached the same shifted shape within our tolerance.** The largest distance between any two of these releases at a matched atom was below 0.000000296 Å. The wheel as a whole had a root mean square residual shift of 0.0102 Å. Both negative controls returned to within 0.000000399 Å of the starting coordinates at every site.

The same **86 atoms** moved at least 0.05 Å in each missed return. Following bonds between those atoms links 82 into one group. Four others had no neighbor above the threshold. The largest shifts were 0.16861 Å at hydrogen 6046 and 0.10993 Å at carbon 3498. All indices start at zero in the [finished follower](all-cuts.md#rebuild-a-balanced-drawing).

These counts were identical for all three released states.

| Minimum displacement (Å) | Carbons | Hydrogens | Total | Largest bonded group |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 715 | 513 | 1,228 | 1,045 |
| 0.05 | 43 | 43 | 86 | 82 |
| 0.10 | 5 | 11 | 16 | 12 |

The distance between bonded atoms 3463 and 3465 increased by 0.03274 Å from 1.54786 Å. This was the largest change in a listed bond length after all three positive releases. These are static endpoints from a constrained model. The repeated local change suggests where to test a repair. It cannot establish what caused the change or how a moving gear would respond.

The [measurements](../reports/released-shape.json) and [11 sets of positions and forces](../reports/released-shape.json.gz) match the original state digests. A separate calculation using scalar distances and a second method for grouping sites reproduced the displacements, largest bond changes and component counts.

### See the change in the gallery

[Follow one tooth after release](../site/README.md#follow-one-tooth-after-release) in the offline gallery. The wheel view shows where the shifts concentrate. Select **Patch** to compare the same 169 atoms across all five trials. In the starting shape each is within 4 Å of at least one of the 86 selected atoms. The group depends on these known outcomes. It cannot be used as an input to a blind prediction.

Use **Site** to follow the bonds from hydrogen 6046 to carbon 3465 and on to 3463. The CSV keeps the entire follower at its original precision. Each row has the source state digest. To check it, pack `x, y, z, fx, fy, fz` consecutively for every site in index order as little-endian 64-bit floats, then take the SHA-256 of the resulting bytes. The forces exclude the applied load. They can be large at the fixed hub.

[Reload the shifted wheel](second-rest.md) to test whether a change persists when the next push starts from the lower-energy shape.

### Recover the coordinates

Use the same environment and paths as in the commands below. The [runner](../scripts/workshop/released_shape.py) needs only one CPU worker. Set `WORK` to an existing working directory. Keep the recovered files in their own folder.

```sh
recover_shape() {
    python scripts/workshop/released_shape.py "$1" --root "$WORK/returns" --library "$LIBRARY"
}
recover_shape inputs
recover_shape measure
recover_shape verify
```

For the first calculation use `record` before `verify` in a checkout with fresh result paths. To read saved arrays and repeat the [coordinate comparison](../src/atompile/released_shape.py) without LAMMPS use `python scripts/workshop/released_shape.py check`. The archive stores the drawing, the initial zero, five full-load states and their five releases. Each state contains six little-endian float64 columns in local atom order, first Cartesian positions in Å, then internal force components in eV/Å. The suffix `.on` identifies full load. For example, `half.26+` is the release following `half.26+.on`.

### Read one displacement

With the current checkout and NumPy, inspect the original, loaded and released positions without starting a simulator. The last three columns in each row are the internal forces.

```python
import gzip
import json
from pathlib import Path

import numpy as np

from atompile import released_shape as study
from atompile.fetch import digest

cfg = study.plan()
path = Path("reports/load-steps.json.gz")
assert digest(path) == cfg["states"]
with gzip.open(path) as src:
    pins = study.expected(cfg, json.load(src))
with gzip.open("reports/released-shape.json.gz") as src:
    part, states = study.decode(json.load(src), cfg, pins)
shift = study.distances(states["zero"][:, :3], states["half.26+"][:, :3])
j = int(np.argmax(shift))
print(j, part.numbers[j], shift[j])
for name in ("zero", "half.26+.on", "half.26+"):
    print(name, states[name][j, :3])
```

The first line gives site 6046, atomic number 1 and a displacement of about 0.1686 Å. For the negative control, use `half.26-`.

## Repeat the calculation

From the project root use the [same LAMMPS library](bevel-flex.md#reproduce-the-comparison) as the original study. Set `LIBRARY` to the shared library and `WORK` to a fresh working directory. These commands use two CPU workers.

```sh
step=scripts/workshop/load_steps.py
python "$step" inputs
python "$step" control --root "$WORK-check" --library "$LIBRARY"
for mode in measure repeat verify
do
    python "$step" "$mode" --root "$WORK" --library "$LIBRARY" --workers 2
done
python "$step" check
```

For a new study run `record` just before `verify`. With both published files `check` needs no new force solves. The [runner](../scripts/workshop/load_steps.py) checks the original single-step force records and reproduces the exact unloaded state for every new path. The [independent scorer](../src/atompile/load_steps.py) checks that the reference stays fixed, that every increment was attempted in order until a stop, and that no second measurement was substituted for a missing release.

Before running either schedule we repeated the **one-step** 3–7 positive load for Move 42 and chain 15, then the 2–6 positive load for the two four-cut wheels. All four records matched, including the unsolved 3–7 and the stopped 2–6.
