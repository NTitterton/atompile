# What would already settled gears feel at the same shaft angles?

[Peak Contacts](peak-contacts.md) held two gears where a rigid launch gave its greatest support force. On the matched starts, the mean force fell from several nanonewtons to a fraction of one when we let the atoms settle. We also found that a carbon atom could move [more than 2.6 Å](contact-bending.md#how-much-did-the-isolated-gears-settle) on an isolated gear. How much of the change in force could be due to the shape of the teeth **before they touch**?

This is a follow-up to both observations. The [protocol](../configs/contact-preparation.json) sets the checks before measuring the contact forces on the separately prepared shapes. These shapes need not be the ones a fabrication process produces.

## Put four states in the same frame

Use the same atom identities, hubs, angles and axes throughout. Each letter names a state we can compare in the simulator.

| State | Positions before contact | Calculation at the two shaft angles |
| --- | --- | --- |
| A | Original drawing | Freeze all sites and measure the force at the recorded peak |
| B | Let each gear settle in isolation | Freeze the resulting shapes and calculate the contact force |
| C | Original drawing | Clamp both hubs and let the remaining atoms settle |
| D | Let each gear settle in isolation | Clamp both hubs and let the remaining atoms settle |

A and C are already in [AtomPile](peak-contacts.md#inspect-a-held-contact). B and D start with the [separated configurations](../reports/separated-gears.json) at 150 Å. Rotate each body to the same two angles, move the axes to their original positions and keep the atom order. A pose may originate from the other interior in the pair comparison.

## How much changes before the teeth can yield?

Measure B at all 256 poses. Keep small gaps, possible reactions between components and unsuccessful force checks visible. Compare an independent sum of interactions between gears with the total force and moments on the two rotors and with the increase in potential energy when bringing them together. The isolated gears have no external load. Evaluate the energy at fixed coordinates.

For each matched triple, subtract the support magnitude at B from A. This is the part of the drop associated with changing the initial shape. Then subtract C from B. A positive result means a lower force at C. Both differences can be negative. Adding them gives the total A to C change. This arithmetic cannot establish the order in which the atoms would have moved, and a large **B** could mean a clash in the selected pose.

Group the 32 position and direction pairs by each combination of source, interior and initial alignment. The primary cases use Move 42 for both the launch and the held pair. Report which comparisons remain possible and use a common subset for the force differences. No value replaces an excluded pose.

## Does the starting shape change the endpoint?

Test D on all 64 primary cases eligible after measuring B. Use the same minimization, checks, fixed hubs and tolerances as C. Compare every atom of the two usable endpoints in the laboratory frame. Count how many pairs agree to 0.001 Å at every site. Keep absolute differences in force and energy even when the coordinates agree. Record stops on either path. Repeat both parts in reverse order on the Spark.

The gears never travel from the separated positions into contact in this calculation. Velocities are zero. It tests the sensitivity of a fixed-angle comparison to preparation. The moving launch still needs its own measurements.

## Reproduce the comparison

Install the [force engine](peak-contacts.md#reproduce-the-contact-check), obtain the [Peak Contacts files](peak-contacts.md#inspect-a-held-contact) and verify the [isolated references](contact-bending.md#repeat-the-comparison). The configuration pins both inputs. Use an empty directory on a machine with sufficient free space for the coordinates. Both calculations use one thread per worker.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUNS=$(mktemp -d)
prepared_contact() {
  python scripts/workshop/contact_preparation.py "$@" \
    --folder artifacts/experiments/peak-contacts --root "$RUNS/$1" --workers 1
}
for operation in measure repeat verify check
do
  prepared_contact frozen "$operation" || break
done
```

With the published reports in place, use `verify` to compare every result to the original. When producing new reports in a clean checkout without the outputs, add `record` between `repeat` and `verify`. After verifying the first measurement, supply its SHA-256 digest to the second pass.

```sh
frozen=$(python -c 'import hashlib, pathlib; print(hashlib.sha256(pathlib.Path("reports/contact-preparation.json").read_bytes()).hexdigest())')
for operation in measure repeat verify check
do
  prepared_contact holds "$operation" --frozen "$frozen" || break
done
```

Use `check` alone to validate the summary against its archived readings and inputs without running LAMMPS. Only a new pair of engine runs can reproduce the terminal coordinates.
