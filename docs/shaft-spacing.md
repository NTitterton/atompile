# Can closer shafts restore engagement?

[Settling the gears separately](prepared-launch.md#did-the-launches-survive) erased all 32 successful nominal starts of Move 42. At 81.5 Å between axes, every prepared start exceeded the phase limit in its first interval. Did changing the rotor shapes or their moments of inertia cause that loss? Can the same rigid parts run again if we move the axes closer together?

## Separate the effects of preparation

The [protocol](../configs/shaft-spacing.json) keeps the drive at 535 pN nm, the viscous brake rated at 1,070 pN nm and the axial offset at −5.75 Å. Both wheels start at rest. They stay rigid once installed. We keep all the original launch tests, including a maximum displacement of 0.30 tooth pitch and a maximum shaft reaction of 8 nN. The motor runs through three 672 ps intervals without a reset. The first interval pays for the initial alignment. Each interval has an 80 eV budget.

On the eight even positions of Move 42, run both directions at 5 fs. First use both original parts, then both prepared parts. Require the original nominal trajectories to match the saved records for the corresponding shapes. Then ask three questions.

- What happens if only the eight-tooth driver changes shape?
- What happens if only the sixteen-tooth follower changes shape?
- If the moments of inertia change but the contacts stay the same, does the result follow the moments or the shapes?

For the last question use both original shapes with both prepared moments, then both prepared shapes with both original moments. These two combinations are numerical controls. All other cases use each rotor's own measured moment.

## Choose one setting on half the positions

With both gears prepared, try 15 center distances from **78.5 to 82 Å**, spaced every 0.25 Å. At each separation try the original nominal angle and Middle, the midpoint between the two seats for opposite loads. Recompute the seats and the cost of moving from the neutral seat before releasing the motor. An unavailable seat counts as a failure.

Rank the 30 combinations by how many of the 16 calibration starts pass all three intervals at 5 fs. Ties favor success in both directions at more positions, then successful first intervals, then more complete runs within the phase limit. Remaining ties favor the smallest change from 81.5 Å, then the nominal angle, then the smaller separation. Publish that choice before the next set of measurements.

## Test the other half

**The primary test is all 16 odd-position starts of Move 42 at the selected setting.** A start must pass at both 5 and 1.25 fs. Compare the same starts at 81.5 Å using both the original angle and the chosen angle rule. Also test the even positions at both steps, sample errors of ±0.5° and apply the single selected setting to Ring 94 without another search.

Both stages repeat in reverse order on the Spark. Check the full trace digests, recorded boundaries, setup arcs, peak forces and energy accounting. These tests revisit previously studied shapes. They ask if changing the assembly can restore motion. They leave out the energy required to manufacture and position the shafts, ongoing deformation, thermal noise and wear.

## Repeat the comparison

Use the [native build](../AGENTS.md#checks) and the [same isolated parts](prepared-launch.md). Set `PEAKS` to the verified Peak Contacts directory, `RUNS` to a new working directory and `PICK` to the SHA-256 of `reports/shaft-spacing-choice.json`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PICK=4d6b48ca11b538ef418586ed69d8a29fa7eec62f92a089e1fd59011a41a0bd3e
spacing() {
    python scripts/workshop/shaft_spacing.py "$@" --root "$RUNS" --folder "$PEAKS" --workers 2
}
spacing calibrate control
for phase in measure repeat verify check
do
    spacing calibrate "$phase"
done
```

For a new report use `record` before `verify`. Keep the [calibration decision](../src/atompile/shaft_spacing.py) fixed for confirmation. The [runner](../scripts/workshop/shaft_spacing.py) needs the matching choice digest before it will use any new setting on odd positions. With the published records alone, run just `check` for each stage.

```sh
for phase in measure repeat verify check
do
    spacing confirm "$phase" --choice "$PICK"
done
```

### Why the order of operations matters

An early control differed from the historical trajectory at position 2. The first implementation computed the driver moment before rotating the driver into its indexed start. The old integrator computed it afterward. A rigid rotation preserves inertia in exact arithmetic, but the two reductions differed by one unit in the last place. We moved the calculation after registration for every assembly, including both crossed controls. The [integrator](../src/nanollm/workshop/shaft_spacing.py) still uses the same drag coefficient, motor torque, step sizes and boundaries. We kept the requirement for an exact match.

On the Spark the corrected calculation reproduced **32 of 32 trajectories** including all three intervals or an earlier stop. All 16 original starts passed. All 16 with prepared shapes failed. The controls used only the eight even positions at 5 fs.

## What changed when the parts settled?

At 81.5 Å the results followed the geometry. On the eight even positions, replacing the moments of inertia alone preserved every start. Preparing the follower alone was enough to lose all 16. These comparisons identify a problem with contact after preparation. They do not isolate an individual tooth or show that the same failure would occur if the gears could flex under load.

| Coordinates used | Moments used | Passed first interval | Passed all three |
| --- | --- | ---: | ---: |
| Original drawing | Original | 16 | 16 |
| Prepared driver only | Each part's own | 8 | 7 |
| Prepared follower only | Each part's own | 0 | 0 |
| Original drawing | Both prepared | 16 | 16 |
| Both prepared | Both original | 0 | 0 |
| Both prepared | Both prepared | 0 | 0 |

**None of the 30 settings restored a complete start** with both parts prepared. Only 15 of 480 starts passed their first interval. The [published ranking](../reports/shaft-spacing-choice.json) selects **79.5 Å and the nominal angle** by its first-interval tiebreak. Five starts passed one interval there and all five failed the second. All 16 completed the prescribed motion, but completion alone earns no pass. Peak support reached 10.78 nN against an 8 nN limit.

We keep this choice for the odd positions and for the [separate feedback experiment](prepared-feedback.md). The [recorded trajectories](../reports/shaft-spacing-choice.json.gz) cover 560 attempts and 202,640,012 integration steps per traversal. The reference case with both parts prepared is part of the 30-setting grid. Both traversals on the Spark matched, including the stops.
