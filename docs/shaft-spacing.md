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

## Did moving the shafts help?

Moving the shafts 2 Å closer helped the teeth stay aligned. **It restored zero of the 16 held-out starts.** At the [old spacing](prepared-launch.md#did-the-launches-survive), the phase error exceeded 0.30 pitch in the first interval of every start. At 79.5 Å, seven stayed within that limit through all three intervals at both step sizes. All 16 still broke the 8 nN shaft limit and missed the required speed at least once.

The table follows the same 16 starts at the odd positions of Move 42, at the nominal angle. The middle columns count passes. The last four count starts that broke that limit in **any** interval. A start can appear in several columns. The report’s `failures` field has a narrower purpose. It records the causes at the first failed interval of each run, so a later force spike can be absent from its counts. In the last row a pass requires both runs to pass and a fault in either run counts once.

| Step | Passed first interval | Passed all three | Late speed | Shaft force | Clearance | Phase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 fs | 1 | 0 | 15 | 15 | 14 | 9 |
| 1.25 fs | 2 | 0 | 15 | 14 | 9 | 9 |
| Both steps together | 1 | 0 | 16 | 16 | 15 | 9 |

Only **position 3, forward** passed the first interval at both steps. The average speed over the second half of each interval must stay between 90% and 110% of target. At 5 fs it fell from 90.43% to 90.15% to **89.96%**. At 1.25 fs the sequence was 90.43%, **89.74%**, **88.38%**. The finer run also reached 8.42 nN in interval three. A short test would have missed both problems. Position 11 in reverse cleared the first interval at 1.25 fs alone.

No run of either gear, including the ±0.5° cases, passed all three intervals even at a single step size. At the odd nominal starts the largest reactions at 5 and 1.25 fs were 10.98 and 10.34 nN for Move 42, and 14.07 and 13.17 nN for Ring 94. Each of the 384 launches still reached 2.016 ns. Both traversals on the Spark matched over 387,072,000 integration steps apiece, including the 16 calibration starts repeated at the chosen setting.

[Check these counts with Python](../examples/assembly/README.md#did-the-launch-last) · [Scores](../reports/shaft-spacing.json) · [All 1,152 intervals](../reports/shaft-spacing.json.gz) · [Try speed feedback](prepared-feedback.md)

These are rigid trajectories of the prepared shapes. They do not establish what a gear that continues to flex would do.

[Slide the gears along their shafts](axial-search.md) to test changes in axial overlap and center distance together, holding the motor constant.
