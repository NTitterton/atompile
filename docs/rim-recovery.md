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
