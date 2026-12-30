# Four ways to return to the original shape

The [rim patch study](rim-patch.md) found 45 edits whose first relaxed state already resembled the displaced rim. Four others returned to the original local shape after a high push. Could any of those four keep the same shape across the whole service test?

Use all four exceptions **16, 19, 20 and 87**. Keep them separate from the seven comparisons in [Return Exchange](return-exchange.md). We selected these specifically because we saw them return once. For each edit there are 23 other cases, or 92 across all four. Repeat the known load as a check. These results cannot contribute to a model's score.

## What counts

Apply the existing static test for independent signed pushes at 875, 1,070 and 1,265 pN nm. Each torque level uses a fresh zero. Require **every one of the 24 cycles** to pass the twist, release, force and energy rules. In addition, at every zero and release the patch of 29 atoms must be within one quarter of the distance between A and B from [the starting shape A](rim-patch.md#find-the-same-patch-across-drawings). An absent or unresolved result cannot qualify. Report the regular service verdict separately and also classify the patch while the load is held.

The [protocol](../configs/steady-patch.json) and [reader](../src/atompile/steady_patch.py) fix the selection and grading before the other loads run. Use the same AIREBO solver and tolerance as the original study. Check the coordinates and forces at every step against a second run in reverse traversal order. Preserve all available 29-site coordinates together with the full state digests. No sequence or motion claim follows from independent releases.

## Repeat the comparison

Use the shared [Service Loads setup](service-loads.md#repeat-the-experiment). Set `STATES` to the directory containing `service-loads` and `LIBRARY` to the pinned LAMMPS shared library. The pilot verifies the parent shape separation and four drawings.

```sh
steady() {
    python scripts/workshop/steady_patch.py "$@" --library "$LIBRARY" --root "$STATES"
}
steady pilot
for level in high middle low
do
    steady measure --level "$level"
    steady repeat --level "$level"
done
steady record
steady verify
```

Skip `record` when validating an existing report. To regrade the compact record alone use `python scripts/workshop/steady_patch.py check`. That command uses the 29-site excerpts. Proving each excerpt comes from the matching full coordinates and forces requires the full verification above.
