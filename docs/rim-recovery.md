# Does the gear come back after removing a local load?

A gear could resist a load and remain bent when it is removed. Earlier we pushed on opposite sides of the same wheel one at a time. The [energy check](sector-flex.md#where-is-the-response-least-like-a-spring) found several cases where the two loaded states together had **lower** internal energy than the two copies of the starting state. This makes the original unloaded geometry a questionable reference.

For each saved endpoint we can remove the external forces, keep the same shaft constrained, relax the gear again and ask where the atoms end up. This is an exploratory comparison. We knew the signed displacements and energies when we set the thresholds. The outcomes leave the earlier stiffness grades unchanged.

## Which shapes and endpoints?

Keep all the complete drawings from the [direct experiment](sector-flex.md) and [the second path to zero](sector-restarts.md). The direct path used a projected bond metric from the initial drawing. The second used the same solver with an intermediate graph-based relaxation. Each comparison starts and ends on **its own path**.

| Initial relaxation | Drawings submitted | Complete drawings | Arcs | Loaded states |
| --- | ---: | ---: | ---: | ---: |
| Direct | 42 | 40 | 80 | 320 |
| Two-stage | 12 | 12 | 24 | 96 |

Two original attempts at a direct measurement stopped early. We preserve both in the [input record](../reports/rim-release-plan.json). Every other drawing has a zero and eight endpoints. Apply nominal moments of ±500 and ±1,000 pN nm in each of two opposite sectors. Each load started at its own drawing's zero. Each release starts at the corresponding loaded state. Preserve the array of site IDs. Never align the results or exchange hydrogens.

## What would count as returning?

Use the same hub and projected metric as for the final stage of the original relaxation. Keep the carbon and hydrogen atoms free except for the carbon sites at radii up to 10 Å. Remove the load in one step. Require the same convergence, force balance, bond and contact checks as before. Recalculate internal forces in the original finished drawing order. Use the [predeclared rules](../configs/rim-recovery.json) and keep both signs, all stops and the actual distances.

The main check asks whether **every atom** is within 0.01 Å of its initial unloaded coordinates and the internal energy is within 0.00001 eV of its initial value. Also check 0.001 and 0.1 Å at the same energy tolerance. An unavailable state cannot count as a return. Both signs must return to pass at a given magnitude. Both magnitudes must pass for a sector, both sectors for a drawing.

This probes a numerical minimization at zero temperature. A different relaxed state need not reflect permanent damage. It gives no recovery time or rate of occurrence. A local force on an isolated gear also differs from the moving contact forces in a transmission.

## How to repeat it

Keep the original two directories of states from both experiments. Use the same [LAMMPS build](bevel-flex.md#reproduce-the-comparison) and set `LIBRARY` to that shared library. Use one numerical thread per process and fresh output space.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/workshop/release_rim.py --plan prepare --verify
PLAN=$(shasum -a 256 reports/rim-release-plan.json | cut -d' ' -f1)
set -- --plan "$PLAN" --library "$LIBRARY" --initial runs/sector-flex \
  --restarted runs/sector-restarts --root runs/rim-release
for step in record verify
do
  python scripts/workshop/release_rim.py "$@" --workers 2 --"$step"
done
python scripts/workshop/check_rim_release.py "$@" --verify
AUDIT=$(shasum -a 256 reports/rim-release-audit.json | cut -d' ' -f1)
python scripts/workshop/grade_rim_release.py --plan "$PLAN" --audit "$AUDIT" --verify
```

When creating new reports, use `--record` with missing outputs before `--verify`. The [measurement](../scripts/workshop/release_rim.py) verifies the starting file hashes. The [audit](../scripts/workshop/check_rim_release.py) checks the hub and recomputes forces, displacements and moments. The [analysis](../src/atompile/rim_recovery.py) compares three geometry arrays at once. Even when the two sides move in opposite directions, signed displacements must add from the initial to the final state.

## Which gears returned?

**One torque direction accounted for every missed return.** With the sign convention and coordinates in this experiment, every negative push returned to the starting shape. After 17 positive pushes the energy fell below its original value and at least one atom stayed more than 0.15 Å away. The signed measurements reuse drawings, contacts and initial states. They are not independent samples of manufactured parts.

| Initial path | −1,000 | −500 | +500 | +1,000 | All signed releases | Both signs and magnitudes on an arc | All eight on a complete drawing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 80/80 | 80/80 | 76/80 | 72/80 | 308/320 | 72/80 | 35/40 |
| Two-stage | 24/24 | 24/24 | 23/24 | 20/24 | 91/96 | 20/24 | 9/12 |

Torque columns give nominal moments in pN nm. Two more direct drawings stopped in the original experiment. Counting them as misses gives 35 full returns in 42 submitted drawings. On the eleven drawings that completed on both paths, both paths gave the same all-eight verdict in every case. The actual jumps could differ.

All the new releases passed the convergence, contact and bond checks. The largest residual distance on a successful return was 0.00000431 Å or less. The smallest miss exceeded 0.158 Å. Changing the distance tolerance from 0.001 to 0.1 Å did not change any verdict. Every miss reduced the internal energy by 0.0160–0.0322 eV.

### One large shift

On `fixed.240317.0420.D` after +1,000 pN nm at sector 0, carbon 206 stayed 1.469 Å from its previous position. Hydrogen 9680 stayed 1.552 Å away. These indices start at zero in the finished follower. A total of **2,434 carbon and 1,755 hydrogen sites** remained more than 0.1 Å away. The energy fell by 0.03216 eV. Both positive loads in the opposite sector produced nearly the same distances and energies.

[![The upper right of a sixteen-tooth gear is pushed counterclockwise. The large shifts on the lower left remain after release.](../examples/assembly/return.png)](../examples/assembly/return.html)

[Compare all eight pushes offline](../examples/assembly/return.html). The arrow marks the sector where the force acts. The dotted arc shows its location after release. The circle marks the site with the largest shift. Switch from +1,000 to −1,000 on the upper right. At the negative load every site returns within 0.000002 Å. At the positive load the largest remaining shift among the 219 carbon sites that actually received the force is only 0.164 Å. The greatest shift anywhere on the gear is over nine times that large.

The opposite sector alone accounts for **71.1% of the sum of squared displacements** after the positive load. Just 0.84% of the squared displacement over the whole gear is along the shaft. These are sums over atoms with equal weights. A large displacement does not tell us how much energy is localized at a site. [Rebuild the drawing or calculate the distances](rim-responses.md#do-different-pushes-reach-the-same-shape) from the full-precision states.

This is a change of relaxed state under a particular sequence of force minimizations. The tests do not measure an energy barrier, demonstrate irreversible damage or establish a useful mechanical latch. The [reverse-pulse experiment](rim-reversal.md) applies a reverse load **starting from the new zero**. The earlier negative tests always started at the original zero.

### Did the energy check give a warning?

Yes, on these drawings. In the earlier loaded measurements, the positive and negative members of a torque pair together can depart from the energy change expected for a linear spring. Every one of the twelve direct and five two-stage pairs with a discrepancy above 10% had a failed return on the positive side. All 191 remaining pairs returned on both sides. A negative sum of the two energy changes alone would have caught eight direct and two two-stage failures. This is an exploratory check motivated by the prior observations.

Of the seven direct edits that improved stiffness on both arcs, six also recovered on every trial along with their respective parents. `fixed.240317.0420.B` was the exception. Of the six edits retested after the two-stage relaxation, one met both stiffness and recovery requirements. The original stiffness scores stand.

See the [returned-state checks](../reports/rim-release-audit.json), [verdicts](../reports/rim-recovery.json), [independent recount](../tests/test_rim_return.py) and [coordinate reader](rim-responses.md#read-one-release). The two passes ran on the same Spark. The field convention is defined by [the initial carbon sites](../src/atompile/free_states.py).
