# Why did two measurements disagree on the same gear?

One of the six [site-by-site designs](body-topology.md#where-did-the-two-stiffness-estimates-disagree) gave incompatible stiffness readings. In a static atomistic simulation, **two arrangements survived at all five angles**. Starting each relaxation from the drawing mixed the two. Taking the angles in order kept them separate.

This is a follow-up to an unexpected result on updated 240318, proposal 446. We picked the design and starting points after seeing the [original readings](../reports/body-paths-twist.json). The original comparison still counts all six designs, including this one. Both follow-up estimates at ±0.1° give about **73%** of reference stiffness. The goal was 80%.

## What changed?

Fix the center and rotate the rim. Call the external torque needed to hold that angle $T$ and the relaxed energy $U$. For a half-width $h$ in radians we can estimate torsional stiffness in two ways.

$$
K_T=\frac{T(+h)-T(-h)}{2h},\qquad
K_U=\frac{U(+h)+U(-h)-2U(0)}{h^2}.
$$

For a locally quadratic response on a single path, both estimate the same curvature. Mixing different arrangements can introduce an energy offset. Dividing by a small angle squared magnifies it.

The original run imposed each angle independently on the drawing. At −0.2° its energy was unusually high. The [follow-up](../scripts/workshop/twist_paths.py) starts from each of two exact solutions of that original test. **Zero** starts at the imposed angle 0°, which still requires a holding torque. From there continue in 0.1° steps to −0.2°. Separately return to the same 0° solution and continue to +0.2°. **Negative** starts at the original −0.2° solution and continues up to +0.2°. At each new angle, change the rim and start the free sites from their preceding positions. Leave the same atoms fixed at the hub.

| Starting method | ±0.1° from torque | ±0.1° from energy | ±0.2° from torque | ±0.2° from energy |
| --- | ---: | ---: | ---: | ---: |
| Independent, original | 13,849 | 13,844 | 13,440 | 22,800 |
| Zero | 13,853 | 13,850 | 13,850 | 13,858 |
| Negative | 13,850 | 13,850 | 13,844 | 13,847 |

All estimates are in eV/rad². On either continuous sequence the largest relative difference was **0.055%**. The two solutions differ in energy by 0.109 to 0.129 eV at the same imposed angle. At −0.2° the original energy was 0.108997 eV above the zero path. At +0.2° the difference was −0.000037 eV. Together they explain the change of about 8,942 eV/rad² in the wider energy estimate.

## Which atoms moved?

The biggest difference across the two paths was at hydrogen **8529**. This atom was already present on the starting H16 drawing as site 10113. It lies about 1.14 nm from the shaft, just beyond the fixed inner cylinder. Numbers below refer to the finished rotor, counting from zero. To reproduce its ordering, use [the recovery example](body-topology.md#reproduce-the-selected-atom-sets) with `"updated", 240318`.

| Distance at imposed 0° | Zero path, Å | Negative path, Å |
| --- | ---: | ---: |
| H 8529 to C 8027, its original carbon | 1.073 | 1.064 |
| H 8529 to C 8026 | 1.789 | 2.084 |
| H 8529 to C 8025 | 2.134 | 1.794 |

The same swap of the nearer neighbor occurred at every angle. The two additional C–H distances fall on opposite sides of the **1.8 Å** counting threshold. Counting close pairs by element can miss *which atoms* are close. These distances alone cannot establish bond formation or breakage.

At all five angles the location of hydrogen 8529 differed by 0.522 to 0.523 Å. Exactly five hydrogens differed by more than 0.05 Å. All carbon sites differed by less than 0.042 Å and all new hydrogen caps by less than 0.023 Å. The [saved comparisons](../reports/twist-paths.json) include the coordinates of the sixteen largest differences at each angle, displacement counts and position hashes.

## How to check

All ten relaxations met the [same force and contact checks](body-cuts.md#why-there-are-two-twist-reports). Repeating them on the Spark gave identical results. The first command checks the curves, known initial points and reported largest distances. The second repeats both sequences in the pinned LAMMPS environment and compares the complete reports.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/twist_paths.py --check reports/twist-paths.json
python scripts/workshop/twist_paths.py --verify reports/twist-paths.json
```

The [separate load test](compliance.md) starts from the zero **torque** equilibrium and continues through loading and release. These imposed-angle solutions say nothing directly about switching at working speed, energy barriers, thermal stability or which arrangement a manufactured gear would occupy.
