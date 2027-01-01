# Can a prepared pair run if we slide one gear along its shaft?

Moving the axes closer [helped Move 42 stay aligned](shaft-spacing.md#did-moving-the-shafts-help) but every start still failed. The previous search left the wheels 5.75 Å apart **along** their axes. Sliding the follower changes which parts of the teeth carry load. Can one fixed installation maintain the requested speed without overloading the shafts?

We know the earlier spacing results. This is a new search on the same two prepared machines. We leave both wheels rigid once they have [settled separately](prepared-launch.md). The moving mass, tooth shapes, motor and brake stay fixed. No speed controller or additional positioning step is available during a run.

## Pick one placement using the even positions

The [protocol](../configs/axial-search.json) tries nine center distances from 78.5 to 80.5 Å in 0.25 Å increments. At each one, the signed axial displacement in Å is one of the following.

```text
−8  −7  −5.75  −5  −4  −3  −2  −1   0   1   2   3   4   5   5.75   7   8
```

Positive means that the follower’s center is higher along the shaft axis. The grid includes the old displacement, its reflection and the centered pair. The driver starts at the same tooth in each comparison. We find a fresh unloaded seat and sample the path to the nominal release angle. A missing seat or a rejected setup counts against the placement.

For each of **153 placements**, start Move 42 at every even position in each direction. Start both shafts at rest. Run the 535 pN nm motor against the same viscous brake rated at 1,070 pN nm. Use 5 fs integration steps. Keep the three consecutive 672 ps intervals, 80 eV per interval, the cost of setup and [all motion limits](shaft-spacing.md#separate-the-effects-of-preparation).

Give priority to the following, in order.

1. More starts passing all three intervals.
2. More positions passing both ways.
3. More starts passing the first interval.
4. More total brake work on starts passing all three. Failed starts contribute zero.
5. A shorter move from the earlier placement at 79.5 and −5.75 Å, then a smaller center distance, then a lower signed axial displacement.

Every **−5.75 Å** case has a prior measurement. Require identical seat scans and nominal trajectories on all 144 of them. The first check at 79.5 Å on the Spark matched both directions from position zero. The full search has 2,448 starts and at most 987,033,600 integration steps per traversal.

## Try the odd positions without moving the shafts again

Publish the ranking and one choice before measuring the other starts. **Success requires 16 of 16 odd-position starts on Move 42** to pass all three intervals at both 5 and 1.25 fs at nominal alignment. Count gains and losses relative to 79.5 and −5.75 Å. Changing the integration step never creates a new start.

Repeat all even starts, require the 16 previously selected trajectories to match, check ±0.5° setup errors and carry the same placement over to Ring 94. Report them separately. The confirmation has 384 launches and at most 387,072,000 integration steps per traversal. Both stages repeat in reverse order on the same host. No result here measures wear, the energy needed to remount the gears or how the moving teeth flex.

## Run the search

Use a checkout with the [native kernels](../AGENTS.md#checks) and the original [Peak Contacts](peak-contacts.md) folder as `PEAKS`. Provide a fresh directory as `RUNS`. Set `CHOICE` to the SHA-256 of the published `reports/axial-search.json` before running confirmation.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
placement() {
    python scripts/workshop/axial_search.py "$@" --folder "$PEAKS" --root "$RUNS" --workers 4
}
placement calibrate control
for phase in measure repeat verify check
do
    placement calibrate "$phase"
done
for phase in measure repeat verify check
do
    placement confirm "$phase" --choice "$CHOICE"
done
```

Use `record` before `verify` for new reports. With published measurements, `check` is sufficient for each stage. The [runner](../scripts/workshop/axial_search.py) stores three calibration files in increasing order of center distance. Each contains 408 groups with the setup scan and two directions. Before confirmation the [scorer](../src/atompile/axial_search.py) must reconstruct the choice from all three files.

## Rechecking a nearly motionless interval

The first search stopped during calibration. At position 12, distance 78.5 Å and axial displacement −4 Å, the reverse start missed the speed requirement in its first interval. By the third interval it barely moved. It still completed all 134,400 steps. The two ways of computing the change in total energy differed by 2.93 × 10⁻¹⁸ eV.

* The integrator adds both changes in kinetic energy to the final contact energy and subtracts the initial contact energy last. The fractional residual was 8.25259 × 10⁻⁷.
* The reader takes the contact energy difference first. Its fractional residual was 8.25552 × 10⁻⁷.

The denominator reached the 10⁻⁸ eV floor. The two ratios differed by more than the reader's tolerance of 10⁻¹⁰. Both were far below the 0.005 energy limit.

For intervals that already fail throughput, the [reader](../src/atompile/axial_search.py) now requires exact agreement with the stored calculation using the integrator's order. It separately checks the other order against the interval endpoints. **Both must give the same energy verdict.** A disagreement stops the run. Passing intervals still use the original check. The stored values, solver, search grid and scoring rules are unchanged.

Replaying the two directions in reverse order on the Spark reproduced the entire group byte for byte (SHA-256 `8c3ca337cb61119a44b8e556e9994746bf72338d9cd2fbf6713c005f244305b7`). Both starts failed. The calibration run starts over in a fresh directory. None of the partial counts enter the ranking.

## Which placement did the even positions select?

**Six starts passed all three intervals at 80.25 Å between shafts and −5 Å along them.** Every pass came in the forward direction, at positions 0, 2, 8, 10, 12 and 14. The previous placement passed none. This gives us one candidate to take into the odd positions. It also gives a reason to read both directions separately.

| Distance, Å | Axial offset, Å | First interval | Three intervals | Positions passing both ways | Within phase for all three | Credited brake work, eV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80.25 | −5 | 8/16 | 6/16 | 0/8 | 9/16 | 684.881 |
| 80.50 | −4 | 11/16 | 5/16 | 1/8 | 16/16 | 569.788 |
| 80.50 | +7 | 7/16 | 4/16 | 0/8 | 15/16 | 455.476 |
| 80.50 | 0 | 5/16 | 2/16 | 0/8 | 16/16 | 226.730 |
| 79.50 | −5.75 | 5/16 | 0/16 | 0/8 | 8/16 | 0 |

The first three rows lead the [ranking](../reports/axial-search.json). The last two show the best centered pair and the earlier setting. The second row kept phase on every start. It also had 11 first failures involving late speed. The rule prioritizes the number of three-interval passes, so only the first row advances.

Across all 153 placements, 341 of 2,448 starts passed the opening interval and 68 passed all three. **118 placements had no sustained passes.** A speed violation in the second half of the first failed interval affected 2,123 starts. A start can fail more than one limit.

Both traversals on the Spark took 905,973,612 integration steps each. The 144 prior launch controls matched. A separate calculation from the [first](../reports/axial-search-1.json.gz), [second](../reports/axial-search-2.json.gz) and [third](../reports/axial-search-3.json.gz) files recovered every rank, credited work total and set of passing starts. The choice is fixed by SHA-256 `00ba9925bd65a7b0114e9ee60ef46e7273b5a529f3992e5e50caaa0ac7f17966`.

### Would a small shift spoil the same start?

At the selected spacing, two of the six passing starts also passed with the shafts 0.25 Å closer and two also passed with them 0.25 Å farther apart. **Only position 0 forward passed all three distances.** The neighboring pair on the closer side kept positions 0 and 14. The farther pair kept 0 and 2.

Across the entire grid, only three placements passed in both directions at even one position. The 68 individual successes comprised 41 reverse and 27 forward starts. The choice with the most passes happened to be entirely forward.

| Placements compared | Complete groups | Groups sharing a passing start | Passing starts shared across a group, summed |
| --- | ---: | ---: | ---: |
| Center distances 0.25 Å apart | 136 | 7 | 9 |
| Axial shifts 1 Å apart | 108 | 5 | 6 |
| Center distance and both ±0.25 Å changes | 119 | 3 | 3 |
| Axial shift and both ±1 Å changes | 81 | 0 | 0 |
| Four corners of a 0.25 Å by 1 Å rectangle | 96 | 0 | 0 |

[Check the map or export the 2,448 starts](../examples/assembly/README.md#do-the-same-starts-work-nearby). These comparisons use the existing calibration measurements. A group counts only where all the required settings were sampled. Neighboring groups overlap. The result describes the sampled placements, with no interpolation or inference about an actual manufacturing tolerance. It does not change the choice for confirmation.

## Did it work at the odd positions?

**Move 42 passed three of the 16 reserved starts.** At 80.25 Å and −5 Å, forward motion from openings 3, 11 and 15 passed all three intervals at both timesteps. The earlier placement at 79.5 Å and −5.75 Å passed none. The change helped, but the target was all 16.

Each step alone counted four successes at these odd openings, with three in common. The table includes the even openings as well. Each count is out of 32 launches in the [confirmation](../reports/axial-launch.json).

| Gear | Setup error | 5 fs | 1.25 fs | Both steps | Openings passing at both steps |
| --- | ---: | ---: | ---: | ---: | --- |
| Move 42 | 0° | 10 | 7 | 6 | 0, 2, 3, 11, 14, 15 |
| Move 42 | −0.5° | 4 | 6 | 1 | 0 |
| Move 42 | +0.5° | 4 | 6 | 3 | 1, 2, 13 |
| Ring 94 | 0° | 0 | 0 | 0 | — |
| Ring 94 | −0.5° | 2 | 0 | 0 | — |
| Ring 94 | +0.5° | 1 | 1 | 0 | — |

Every common pass was forward. **No start survived both timesteps at all three alignments.** Of the six even starts that guided selection, only 0, 2 and 14 remained at the shorter step. This placement cannot reliably launch the prepared pair under the tested changes. The [feedback experiment](common-drive.md#how-much-work-did-the-lighter-pairs-deliver) uses different seating and motor control.

Both Spark traversals agreed on [384 launch records](../reports/axial-launch.json.gz), 387,072,000 integration steps per pass. Sixteen previous nominal trajectories matched. A second calculation applied the interval limits and recovered the passes, disagreements, and gains over the earlier spacing.
