# How precisely must the gears line up?

A [six-carbon repair](exchange-drive.md#did-the-six-carbon-repair-pass) started both ways from all 16 positions when we [put the follower halfway between its loaded angles](start-angle.md#did-one-angle-work-in-both-directions). Those angles depend on the teeth facing each other. The difference between the smallest and largest correction was 1.35°. Can we use the same nominal alignment everywhere? What happens if a fixture misses its target by half a degree, or the motor runs for three times as long?

## Set the follower once

The [protocol](../configs/angle-tolerance.json) names move 42 on Cut 34 as the primary drawing. Ring 94 is the heavier regular control. These designs share outer teeth, axis positions and exposed contacts. They differ inside. Both passed all eight static tests. Each starts at rest with a fixed shaft spacing of 81.5 Å and axial offset of −5.75 Å.

| Center | How to set it | Errors tested |
| --- | --- | --- |
| Unloaded | Let the follower settle at zero applied torque | 0° |
| Middle | Average the two equilibrium angles at ±1,070 pN nm for this pair of teeth | −0.5°, 0°, +0.5° |
| Nominal | Align the reference tooth centers with the prescribed mesh phase | −0.5°, 0°, +0.5° |

One follower tooth pitch spans 22.5°. Add the error with the same sign in the laboratory frame for both directions. Measure the setup arc from Unloaded at 257 points. Apply the [original preparation limits and charges](start-angle.md#account-for-setup). The fixture holds the angle only until release. It has no mass or dissipation in the model. The three settings at each center sample a possible alignment error. They cannot establish that every intermediate angle works.

## Keep running after the first interval

Apply a steady signed 535 pN nm to the driver against the original viscous brake rated at 1,070 pN nm. Run for **2,016 ps** at both 5 and 1.25 fs. This is enough time for three follower revolutions at the target speed. The actual angle follows from the dynamics.

Grade each of three consecutive 672 ps intervals using the [original launch checks](service-motion.md). There is **no reset**. Retain the current angles, velocities, contact forces and tooth phase at each boundary. Subtract the initial time and cumulative brake work when computing an interval's elapsed time and output work. Apply the 80 eV supply limit separately in each interval. Count positive motor work and any net loss in stored energy within that interval. Charge preparation once, in the first interval. A stop or missing interval fails the remaining duration.

For each center and each of 32 starts, require success at all three settings in all three intervals and at both step sizes. Compare that count with exact alignment and list the starts lost after the first interval. Report positions where **both** directions work. A minimum delivered torque requires complete coverage and uses the lowest interval mean. The primary test is Middle on the repaired drawing. Compare Nominal with Middle and repeat the analysis on Ring 94. The earlier 128-start score includes other drive modes and stays separate.

## Did one nominal alignment work?

**Yes for the six-carbon repair at the exact setting.** A single nominal phase worked from all 16 positions in both directions for all 2,016 ps. The lowest interval mean torque was 948.08 pN nm. Finding the midpoint separately for each pair of teeth raised that floor to 960.33 pN nm. Its largest support load fell from 7.15 to 6.81 nN. Releasing the teeth from unloaded equilibrium gave just 16 of 32 starts and a peak of 10.78 nN.

| Drawing and target | Exact, through intervals 1 → 2 → 3 | −0.5° | +0.5° | Pass at all three settings | Positions working both ways at all three |
| --- | --- | --- | --- | --- | --- |
| Repair, Middle | 32 → 32 → 32 | 31 | 31 | **30/32** | 14/16 |
| Repair, Nominal | 32 → 32 → 32 | 28 | 30 | 26/32 | 10/16 |
| Ring 94, Middle | 31 → 30 → 30 | 27 | 26 | 19/32 | 5/16 |
| Ring 94, Nominal | 31 → 31 → 31 | 29 | 28 | 24/32 | 8/16 |

The error columns require all three intervals. **Neither target kept all starts working with the sampled errors.** For the repaired gear the two Middle misses differed. Position 4 forward failed at −0.5° and position 6 reverse at +0.5°. Both failed in the first interval. At Nominal −0.5° the position 6 reverse launch passed the first interval at both steps but failed the settling check in the second at 1.25 fs. No torque floor applies to an incomplete set.

The advantage of Middle reversed on the control. Ring 94 lost position 3 forward in the second interval at exact Middle. At Middle +0.5° it lost position 9 forward only in the third. Matching exterior teeth leave room for different motion as inertia changes.

[All grades](../reports/angle-tolerance.json) and [launch summaries](../reports/angle-tolerance.json.gz) come from two traversals on one Spark. Each made 896 integrations and took 903,168,000 steps. Every trace digest and grade matched across traversals. Agreement on a repeat still allows differences between step sizes. These fixed-axis, rigid simulations cover three short intervals without noise or wear.

## Reproduce the comparison

Use the [native build](../AGENTS.md#checks) and the [same original drawings](start-angle.md#reproduce-the-setup-and-the-launches). First verify the previous launch records and preparation paths. Set `RUNS` to a new working directory for these two traversals. An interrupted traversal can resume.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
task=scripts/workshop/angle_tolerance.py
python "$task" control
python "$task" measure --root "$RUNS" --workers 4
python "$task" repeat --root "$RUNS" --workers 4
python "$task" verify --root "$RUNS"
```

Use `record` before `verify` to create new outputs. Use `check` to regrade the saved summaries with the original setup geometry. The [runner](../scripts/workshop/angle_tolerance.py) requires exact first-interval results for the earlier Unloaded and Middle cases. It compares all trace digests, interval endpoints, sampled setup paths and grades across traversals in opposite order. Each interval includes the full 14 values at the midpoint and at the highest support force, driver speed and tooth phase error and the smallest contact gap. These samples let you check the reported extrema. Verifying that no earlier or larger peak was missed requires repeating the integration. The [reader](../src/atompile/angle_tolerance.py) uses a shared boundary between intervals, checks signed work and energy changes, then intersects passes by position and direction.

## Inspect a launch

[Half a degree](../site/README.md#try-half-a-degree) follows the same pair of shafts through all three intervals. The [sampling checks](gallery-alignment.md#three-starts-to-inspect) compare each starting orientation with the actual coordinates in the drawing and each replay with the recorded trajectory.
