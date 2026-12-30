# How does a flexible gear change shape?

Take the seventeen loaded rims that relaxed to a different, lower energy shape after a [positive push](rim-recovery.md#which-gears-returned). Call the original zero A and the new zero B. If every atom moved straight from A to B, which part of that path would cost the most energy? Can the wheel bend around it by moving atoms in a different order?

The [reverse-pulse experiment](rim-reversal.md) starts from B and tests which shape remains after a series of loads. Here we keep both ends fixed and look at the **intermediate positions**. The seventeen cases include related load histories on the same drawing. Keep each history separately. Both observations can be useful even if we cannot build a working switch.

The [17 endpoint pairs](../reports/shape-change-plan.json) start from **eight distinct initial states**. Each observed B has a different hash, even when two versions agree within the recovery tolerance. The largest atom shift on a history ranges from 0.158 to 1.552 Å. A large movement by one atom need not dominate the collective coordinate.

## Two paths between the same two states

Use the original atom identities. Hold the hub carbons at their drawing coordinates. To measure progress, form a vector $d=B-A$ of all the changes in position, including hydrogen. For an atomic drawing $x$, define

$$
s(x) = \frac{(x-A)\cdot d}{d\cdot d}.
$$

The straight path sets $x=A+s d$. At $s=1/2$, every atom sits at the midpoint of its two positions. Now give the atoms room to relax while holding **one number** fixed. The wheel can move unevenly. One side might be closer to B and the other side closer to A.

1. Divide the chord into eight equal intervals. At each of the seven interior points, start from the straight interpolation. Keep its progress fixed. Minimize the internal energy subject to that constraint using the same carbon and hydrogen potential as in the original experiments.
2. Require the norm of the remaining force along the allowed directions to be at most $10^{-6}$ eV/Å. The hub and the imposed progress each supply a reaction. Report the force needed to keep the progress fixed separately.
3. Join the two ends and the seven new positions with straight segments. For **both** paths, evaluate the energy at 65 points including the endpoints. Check the atoms along the segments too. A low energy at the knots need not give a low energy between them.

The [comparison](../configs/shape-change.json) subtracts the highest of the 65 sampled energies on the bent path from the highest on the straight one. A positive number means that bending lowered the measured peak. Keep differences within 0.00001 eV as ties. Report every unresolved or damaged path. The comparison cannot determine the lowest possible energy barrier. A discrete set of samples can even miss the highest point between two of its own samples.

## How much does a push help?

Use the same tangent force $F$ on the same carbon sites as the original probe. At each sample $x$, relative to a chosen start $x_0$, compute

$$
E(x) - E(x_0) - F\cdot(x-x_0).
$$

For a forward push, start at A with the original positive torque. For a reverse push, start at B with a negative torque of the same magnitude. Also try the reverse push from the opposite side of the wheel. Use the existing paths for all three calculations. A force applied during the optimization could change the path itself.

These are static calculations. They give no switching rate, useful output, resistance to thermal noise or evidence of a permanent change under operation.

## Did bending lower the peak?

**Yes for the 15 paths that met the force and contact checks.** The effect varied by a factor of about 600. At one end, bending lowered the highest sampled internal energy by 0.043 meV. At the other it saved 26.003 meV. A millielectronvolt is one thousandth of an eV.

In [the large displacement on drawing D](rim-recovery.md#which-gears-returned), over four thousand atoms had moved by more than 0.1 Å. Moving the atoms in a straight line from A to B would take the rim up to **31.48 meV above A**. Allowing uneven movement cut that to **5.48 meV**. That is an 82.6% reduction on these two paths. B is 32.16 meV lower than A, so the same peak on the bent path is 37.64 meV above B.

The largest effect came from **one drawing**. The three direct histories of `fixed.240317.0420.D` start at the same A. They account for all three internal reductions above 1 meV. The median reduction over the 15 resolved histories was 0.04574 meV. Grouping the results by their seven distinct initial states and taking the median of those medians gives 0.12094 meV.

| Energy sampled | Bent peak lower | Tied | Bent peak higher | Median reduction, meV |
| --- | ---: | ---: | ---: | ---: |
| Without a push | 15 | 0 | 0 | +0.04574 |
| Positive torque starting at A | 3 | 0 | 12 | −0.47220 |
| Negative torque starting at B | 15 | 0 | 0 | +0.74484 |
| Negative torque at the opposite sector starting at B | 14 | 0 | 1 | +0.54292 |

Adding a load changes which path looks favorable. With the original positive torque, only the three histories from D still favored bending. For the sector 0 push at 1,000 pN nm, no sampled point on that bent path exceeded the starting potential. That leaves open what happens between samples and whether the loaded rim follows this path.

### Where did the peaks occur?

**Between the relaxed positions in every resolved case.** Checking only the seven interior knots and two ends would have put D’s highest sample at 1.98 meV above A. Along the straight segment between knots three and four, the measurement at 27/64 progress reached 5.48 meV. Even this denser grid gives a sampled peak. An alternative route or a finer grid could change it.

All 2,210 measurements across the two paths and 17 histories passed the contact checks. The two unresolved histories both used `direct.fixed.240317.0420.A` at sector 0. At the first interior knot the remaining force in the plane was 0.00222 eV/Å after the 500 pN nm history and 0.00459 eV/Å after 1,000 pN nm. The final solver stopped on local curvature in both cases. We left both out of the paired peak comparison and kept their coordinates’ digests and force records in the [samples](../reports/shape-change.json.gz).

To check the gap between the knot and segment measurements, run this on the [recorded paths](../reports/shape-change.json) from the repository root.

```python
import gzip
import json

with gzip.open("reports/shape-change.json.gz") as stream:
    paths = json.load(stream)
data = paths["direct.fixed.240317.0420.D.0.1000"]["curves"]
for route in ("straight", "bent"):
    points = data[route]
    energy = [1000 * (p["energy_eV"] - points[0]["energy_eV"]) for p in points]
    print(route, max(energy[::8]), max(energy), energy.index(max(energy)))
```

## Check the projections

[The minimizer](../src/nanollm/workshop/shape_planes.py) uses a linear change of coordinates $T$ to take larger steps along the softer directions. Take the mobile components of $d$ and normalize them to get $u$. A proposed optimizer step $w$ cannot change progress if $w$ is perpendicular to $T^{\mathsf{T}}u$. The program removes the component of $w$ in that direction before multiplying by $T$. It also removes any residual component along $u$ in Cartesian coordinates. Gradients use the transpose of the same operation in reverse order. In the saved measurements, `constraint_eV_A` is the signed force along $u$ that would cancel the corresponding part of the internal force. `tangential_eV_A` is the norm in the plane, which excludes both the hub reaction and the force along $u$.

A [test with a known solution](../tests/test_shape_planes.py) uses a spring four times as stiff in one direction as in the other. At half progress the sum of the two displacements is fixed at 2. Moving on the chord gives 1 and 1. The constrained minimum has displacements 1.6 along the soft axis and 0.4 along the stiff axis. Both forces then have the same magnitude.

## Reproduce the comparison

Use the [Rim Reversal inputs](rim-reversal.md#repeat-from-the-two-saved-zeros) and the same serial simulator. Keep the original state directories unchanged. Each interior position starts afresh. Run `plan` before `confirm` when creating a new selection. Use `pack` before `verify` when assembling new results. The last command reads only the saved plan and samples.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
script=scripts/workshop/shape_change.py
set -- --initial runs/sector-flex --restarted runs/sector-restarts \
  --releases runs/rim-release --root runs/shape-change \
  --library "$LIBRARY" --workers 2
python "$script" confirm "$@"
pin=$(sha256sum reports/shape-change-plan.json | cut -d' ' -f1)
for step in measure repeat verify
do
  python "$script" "$step" --plan "$pin" "$@"
done
python "$script" check --plan "$pin"
```
