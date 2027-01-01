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
