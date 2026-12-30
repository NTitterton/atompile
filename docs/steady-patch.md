# Four ways to return to the original shape

The [rim patch study](rim-patch.md) found 45 edits whose first relaxed state already resembled the displaced rim. Four others returned to the original local shape after a high push. Could any of those four keep the same shape across the whole service test?

Use all four exceptions **16, 19, 20 and 87**. Keep them separate from the seven comparisons in [Return Exchange](return-exchange.md). We selected these specifically because we saw them return once. For each edit there are 23 other cases, or 92 across all four. Repeat the known load as a check. These results cannot contribute to a model's score.

## What counts

Apply the existing static test for independent signed pushes at 875, 1,070 and 1,265 pN nm. Each torque level uses a fresh zero. Require **every one of the 24 cycles** to pass the twist, release, force and energy rules. In addition, at every zero and release the patch of 29 atoms must be within one quarter of the distance between A and B from [the starting shape A](rim-patch.md#find-the-same-patch-across-drawings). An absent or unresolved result cannot qualify. Report the regular service verdict separately and also classify the patch while the load is held.

The [protocol](../configs/steady-patch.json) and [reader](../src/atompile/steady_patch.py) fix the selection and grading before the other loads run. Use the same AIREBO solver and tolerance as the original study. Check the coordinates and forces at every step against a second run in reverse traversal order. Preserve all available 29-site coordinates together with the full state digests. No sequence or motion claim follows from independent releases.

## Did the repairs hold at other loads?

**All four edits passed all 24 independent tests** with no settling push. All 92 additional cases passed, along with the four cases used to choose the edits. The unedited gear missed a return once in 24 tests. Each repair relocates an eight-carbon chain. The gear pair still weighs **130,736.706 Da**.

| Edit | Approximate cut and fill angles | Largest twist (millidegrees) | Smallest margin (millidegrees) | Furthest from A, relative to the A to B distance |
| ---: | --- | ---: | ---: | ---: |
| 16 | 76° to 114° | 39.9119 | 0.0881 | 2.63% |
| 19 | 132° to 71° | 39.7915 | 0.2085 | 3.45% |
| 20 | 132° to 114° | 39.8336 | 0.1664 | 2.18% |
| 87 | 312° to 293° | 39.8534 | 0.1466 | 2.90% |

The limiting case was the same for every repair. A negative push of nominal magnitude 1,265 pN nm on opposite sectors 2 and 6 came closest to the 40 millidegree limit. **Edit 19** left the most room. It makes the same cut as edit 20, but fills an opening at 71° instead of 114°. Even at full load, the patch stayed within 3.46% of the A to B distance across all 204 observations, well within the 25% cutoff.

These are four ways to preserve the starting local shape on this gear. The [initial screen](rim-patch.md) provided the candidates. They earn no credit for any model. All loads start from the unloaded reference. The experiment does not establish durability or performance in motion.

[Graded results](../reports/steady-patch.json) · [Patch coordinates and state digests](../reports/steady-patch.json.gz) · [All 88 screened repairs](../reports/return-exchange-plan.json)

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

## Find the eight atoms

[![Edit 19 moves eight carbon sites between openings. Its shape at the marked tooth stays in A.](../examples/assembly/carbon-map.png)](../examples/assembly/carbon-map.html)

Open the [repair viewer](../examples/assembly/carbon-map.html) from a checkout. Choose a repair or step through the 88 candidates. The drawing compares the carbon sites before relaxation. The labels and shifts come from the simulation including hydrogen. Its one common test is the negative push on sectors 0 and 4 at nominal 1,265 pN nm. The four follow-up cards report the minimum margin over **all** 24 cases. The image download saves the current drawing and the measured result together.

Rebuild the map from the repository root using the same Python environment as [Return Exchange](return-exchange.md).

```sh
python scripts/workshop/carbon_map.py --verify
```

The builder checks all carbon positions, restores the links between retained sites, compares the 29 patch coordinates before relaxation and verifies each drawing and verdict against the published reports. The viewer rounds positions to the nearest 0.002 Å. Angles identify the center of each chain in the original drawing. They stay fixed while the camera rotates.
