# Why do close carbon pairs appear on every usable gear?

The strict check in [Flexible Finals](flexible-finals.md#could-the-flexible-model-hold-the-same-poses) dropped every usable pose, including every usable one on the reference. It asks whether two carbon atoms on the **same** wheel sit less than 2 Å apart despite having no edge between them in the original drawing. The test counts pairs already present at the start and pairs seen at the end. It cannot tell us how a pair got there.

The seven starting drawings and published counts were available when we planned this [follow-up](../configs/close-carbons.json). All seven drawings had zero extra C–C pairs. Every available endpoint had six to nine, all on the large gear. In the first new state, two atoms just inside the cutoff shared two carbon neighbors. Those four atoms form a cycle in the drawing with the close pair on a diagonal.

## Does the gear have to touch its partner?

Take each rotor out of the assembly. Leave its central carbon atoms fixed within 10 Å of the shaft. Relax everything else with zero applied torque, using the same LAMMPS build, AIREBO potential and open boundaries. Repeat in the opposite order. Check each energy and set of forces in a fresh instance of the engine. Report residual forces and retain any failed checks.

Compare pairs in three configurations on each rotor. Use the unrotated drawing, the isolated relaxed rotor and the recorded endpoint at each signed load. Rigidly seating a drawing preserves all its internal distances. Index sites from zero within the original rotor. Remove the listed edges in either order. For each close pair report the original distance, the isolated distance and the carbon sites directly bonded to both in the drawing. Record any central anchors. Compare exact site identities within a drawing, keeping the two rotors separate.

Use all 384 requests in [Held Shapes](held-shapes.md), including the two without atom arrays and the 127 historical endpoints in [Loaded Mesh](loaded-mesh.md). Count the signed requests with any close pair at each of six strict distance cutoffs. Keep failed and unresolved requests separate from usable ones.

A pair present on the isolated gear can arise without a mating tooth or an external load in this simulation. A pair seen only at the loaded endpoint does not isolate the cause. Contact, torque, rotation of the hub and the numerical path to a stationary point can all differ. These are comparisons of stationary configurations. We retain the original torque and geometry verdicts throughout.

## Reproduce the comparison

Use the public [Held Shapes](held-shapes.md) and [Loaded Mesh](loaded-mesh.md#read-an-atomic-state) downloads. The [reader](../src/atompile/close_carbons.py) matches historical requests by their original IDs. It checks the ordering of the atoms, bonds and central clamps on all three shared drawings, then checks each position and force array against its own recorded digest. The check uses one atom array at a time.

```sh
python scripts/download_experiments.py held-shapes
python scripts/download_experiments.py loaded-mesh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/close_carbons.py check
```

To reproduce the seven new controls from the starting coordinates, use the [pinned LAMMPS build](bevel-flex.md#reproduce-the-comparison) on the same platform. Replace the library path if needed. Use an empty run directory for a fresh solve. The [runner](../src/nanollm/workshop/close_carbons.py) stores the full positions and forces in drawing order, even though the engine receives the central atoms first. The group labels in that input determine the ordering. All atoms interact within one rotor.

```sh
for stage in measure repeat verify
do
    python scripts/workshop/close_carbons.py "$stage" \
        --root runs/check-isolated --library .local/build/force/liblammps.so
done
```

The optimizer works at zero applied load. Use the existing two-stage [free rim solve](../src/nanollm/workshop/sector_forces.py), the metric from [Loaded Mesh](../src/nanollm/workshop/loaded_mesh.py) and a final target of 10⁻⁶ eV/Å for the norm over all free components. The metric scales the optimizer's steps. Only AIREBO contributes energy. The repeated measurement checks reproducibility on the same hardware.

## Which pairs also appeared in isolation?

**The seven pairs on each isolated follower appeared in every usable pose of that wheel.** No load, driver or tooth contact was necessary for the seven to approach within 2 Å. The smaller driver had zero such pairs in isolation and at all 382 loaded endpoints.

| Follower | Usable poses | Same seven pairs | Seven plus one more |
| --- | ---: | ---: | ---: |
| Uniform | 32 | 18 | 14 |
| Two cuts, learned | 30 | 17 | 13 |
| Two cuts, search | 34 | 20 | 14 |
| Whole rim, self-play | 29 | 17 | 12 |
| Whole rim, local | 32 | 18 | 14 |
| Indexed | 37 | 26 | 11 |
| **All** | **194** | **116** | **78** |

The seven pairs accounted for 1,358 of the 1,436 observations of a close pair in a usable pose. In 72 poses, sites 3437 and 4072 also came within 2 Å. In six others, sites 1585 and 4124 did. All six came from the **same input angle and negative load** (`157-m`), once per drawing. Each pair spans the diagonal of a four-carbon cycle in its drawing. Both sites can move. They share two bonded carbon neighbors, and there is no direct edge between the sites.

**A change of 0.004 Å in the diagnostic cutoff changes what we see.** All 382 endpoints with an atom array had a pair closer than 1.999 Å. None had one closer than 1.995 Å. The shortest distance was 1.99532 Å. This explains why the outer screen alone gave no way to rank these designs. We keep every original verdict. The observation cannot establish either the formation or the absence of a bond.

Among the 86 failed poses, all kept the seven pairs and 37 had an additional one. Of 104 unresolved cases, 102 had atom arrays. Six of those lacked a member of the isolated set and 36 had at least one additional pair. The two missing endpoints are listed by key in the [report](../reports/close-carbons.json).

## Look up a pair

For example, Uniform’s sites **607 and 1405** are 2.18656 Å apart in the drawing, 1.99783 Å apart after relaxing the follower alone and 1.99808 Å apart at input zero under positive load. Sites 606 and 1406 complete their ring. Compare this with sites **1585 and 4124**, which sit 2.41296 Å apart after the isolated relaxation and 1.99969 Å apart in the usable loaded pose `157-m`. The two observations ask different questions about a local geometry change.

The following uses only Python and the [compressed record](../reports/close-carbons.json.gz) with the [summary](../reports/close-carbons.json).

```python
import gzip
import hashlib
import json
from pathlib import Path

p = Path("reports/close-carbons.json")
report = json.loads(p.read_bytes())
blob = Path(str(p) + ".gz").read_bytes()
assert hashlib.sha256(blob).hexdigest() == report["archive_sha256"]
data = json.loads(gzip.decompress(blob))
wheel = "0" * 16
by_pair = {tuple(a["sites"]): a for a in report["rotors"][wheel]["identities"]}
row = next(r for r in data["poses"] if r["key"] == "157-m-" + wheel)
for i, j, loaded in row["pairs"]["follower"]:
    pair = by_pair[i, j]
    print(i, j, pair["original_A"], pair["isolated_A"], loaded)
```

Each new control in `data["controls"][wheel]["control"]["atoms"]` uses drawing order with three coordinates in Å followed by three forces in eV/Å. The two Spark solves reproduced all seven arrays. The largest isolated free-force norm was below 10⁻⁶ eV/Å. A separate check changed the LAMMPS ordering back to the original site order and recomputed energies and forces. The largest changes were below 3.13 × 10⁻¹⁰ eV and 1.30 × 10⁻¹⁴ eV/Å. A second neighbor calculation on the two public archives recovered the same pair identities and counts.

After [removing the driver and the applied torque](released-rims.md#which-gears-came-back), the follower matched its isolated control within tolerance in only six of 18 tests. In five other cases the same pairs passed the distance screen even though the coordinates differed.
