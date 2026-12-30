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
