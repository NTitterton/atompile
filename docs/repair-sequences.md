# Will an eight-carbon repair hold through a series of pushes?

[Four repairs](steady-patch.md#did-the-repairs-hold-at-other-loads) each passed 24 tests when every load started from the same equilibrium. Edit 19 had the most twist margin. A series of small changes during release could still leave the rim in a different shape. Here each released position becomes the starting point for the next push.

## How to qualify

Apply both [Load Sequences](load-sequences.md#follow-the-same-gear-through-every-cycle) to **each** of edits 16, 19, 20 and 87. All four pairs have mass 130,736.706 Da. Each path starts fresh. The first begins with the negative push that displaced the original rim. The second finishes with it. No extra pulse prepares the gear.

* Track displacement and energy after release against the immediately preceding unloaded state and the start of the path. Keep the 20–40 millidegree twist window.
* Measure the shape of the same [29-atom patch](rim-patch.md#find-the-same-patch-across-drawings) at the start, under each load and after each release. At every unloaded state its distance from A must be at most one quarter of the distance from A to B.
* Require all 48 cycles for one repair. A missed target with a resolved release still supplies the next geometry. A missing release stops the path and the remaining requests count as failures.
* Match the first step of each path to its independent test, including the exact state hashes and patch coordinates. Repeat both paths in a separate run, exchanging their order. Recheck positions, forces, energies, deflection and drift before comparing the records.

The [protocol](../configs/repair-sequences.json) fixes these tests after the independent measurements were known. All four come from screening the same parent. This experiment measures a small number of static load sequences in AIREBO. Neither continuous operation nor fatigue life follows from it.

## Which repairs returned on every step?

**All four repairs passed 48 of 48 steps without a settling pulse.** The [untreated parent](load-sequences.md) passed 23 of 48. It changed its resting shape on the first descending push. Each repair moved one chain of eight carbon atoms elsewhere inside the gear and kept the same mass.

| Edit | Descending | Ascending | Largest twist (millidegrees) | Margin to 40 (millidegrees) | Largest shift from path start after release (Å) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 24/24 | 24/24 | 39.9119 | 0.0881 | 8.46 × 10⁻⁷ |
| 19 | 24/24 | 24/24 | 39.7915 | 0.2085 | 5.03 × 10⁻⁷ |
| 20 | 24/24 | 24/24 | 39.8336 | 0.1664 | 6.19 × 10⁻⁷ |
| 87 | 24/24 | 24/24 | 39.8534 | 0.1466 | 6.71 × 10⁻⁷ |

**Edit 19 still had the largest margin.** All four came closest to the twist limit on a negative 1,265 pN nm push at sectors 2 and 6. Across the 96 matched loads, changing the order moved the measured twist by at most 0.000065 millidegrees. Treat the very small residual differences as numerical results from this solver.

All 200 unloaded states (eight starts and 192 releases) remained within 0.53% of the A to B distance from A. Even the 192 loaded states stayed within 3.46%. The threshold for unloaded states was 25%. The largest absolute energy change on release from a path’s starting energy was below 4 × 10⁻⁹ eV.

The [screen](rim-patch.md) and the independent tests identified these four candidates. The trained policies chose **edit 63**, which passed 15 of 48 on the same paths. The four successful repairs show what was available to find. The model comparison keeps the original choices. A second traversal on the same Spark reproduced every saved state.

[Read the full atom histories](repair-cycles.md) · [Scores and patch distances](../reports/repair-sequences.json) · [Trial records and 29-site positions](../reports/repair-sequences.json.gz)

## Repeat the experiment

Follow [the Service Loads setup](service-loads.md#repeat-the-experiment). Choose a fresh directory for `PATHS` on the machine running the solver and point `LIBRARY` at its pinned LAMMPS library.

```sh
series() {
    python scripts/workshop/repair_sequences.py "$@" --root "$PATHS" --library "$LIBRARY"
}
series inventory
for role in edit-16 edit-19 edit-20 edit-87
do
    series measure --role "$role"
    series repeat --role "$role"
done
series record
series verify
```

Omit `record` when checking an existing report. To regrade the compact ledger without the full atom states, run `python scripts/workshop/repair_sequences.py check`. The full verification is needed to certify that the 29-site excerpts came from the corresponding atom states.
