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

## How much of the lower force came from the initial shape?

**Most of it was already present with the individually settled gears frozen.** On Move 42 at its own Middle peaks, the mean support force fell from **5.258 to 0.250 nN** when we changed the shape alone. Relaxing the original gears together gave 0.154 nN. The difference between A and B was 98.1% of the difference between A and C. On Unloaded the corresponding fraction was 95.7%. These are ratios of mean differences within two different sets of usable poses.

Each row uses one common subset for A, B and C. Forces are means in nN. The last column counts poses in which C was lower than B. No row covers all 32 planned cases.

| Peak from | Gear held | Start | Poses | A | B | C | A − B | B − C | C lower |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Move 42 | Move 42 | Middle | 28 | 5.258 | 0.250 | 0.154 | 5.008 | 0.096 | 14 |
| Move 42 | Move 42 | Unloaded | 27 | 6.088 | 0.389 | 0.132 | 5.699 | 0.257 | 20 |
| Move 42 | Ring 94 | Middle | 28 | 5.255 | 0.352 | 0.156 | 4.903 | 0.196 | 15 |
| Move 42 | Ring 94 | Unloaded | 23 | 6.297 | 0.215 | 0.121 | 6.082 | 0.094 | 14 |
| Ring 94 | Move 42 | Middle | 28 | 5.565 | 0.472 | 0.158 | 5.093 | 0.314 | 15 |
| Ring 94 | Move 42 | Unloaded | 25 | 5.857 | 0.258 | 0.158 | 5.599 | 0.100 | 17 |
| Ring 94 | Ring 94 | Middle | 27 | 5.577 | 0.273 | 0.151 | 5.305 | 0.121 | 16 |
| Ring 94 | Ring 94 | Unloaded | 25 | 5.857 | 0.452 | 0.149 | 5.405 | 0.303 | 17 |

On Move 42 at its own Middle peaks, C was lower than B in only **14 of 28** cases. The median difference B − C was 0.000035 nN. One difference reached 2.061 nN. On two other poses, IDs 213 and 246, the new initial shape increased the force above the original rigid peak. Preparing a gear separately can also bring it too close to its partner.

Both Spark passes reproduced the [frozen readings](../reports/contact-preparation.json.gz). Of 256 poses, 238 passed the independent checks on B. Eighteen had a gap below the threshold and 13 of those had an atom pair within the reactive cutoff. No force on B is reported for them. The [matched triples](../reports/contact-preparation.json) retain 211 poses across the eight groups. The missing cases include large rigid peaks. Do not substitute these subsets for the paired alignment comparison in [Peak Contacts](peak-contacts.md#did-the-alignment-advantage-survive-relaxation).

The preparation difference leaves a much smaller change to explain in the available static measurements. The A to C drop alone overstates the evidence for tooth compliance. None of the three states measures how a flexible gear would transmit power in motion.

The [offline view](gallery-deflection.md#read-the-force-table) shows these forces as Drawing, Isolated and Held. A warning flags references that failed the gap check.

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
