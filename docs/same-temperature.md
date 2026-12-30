# What if we start every push from exactly the same heated state?

The [first heated comparison](warm-rim.md#how-stable-were-the-numbers) raised an energy warning in 41 of 48 loaded trials. Halving the integration step left the sign decisions intact on the small control set. For the uncut gear, however, the half difference between the two readings moved by 7.22 millidegrees. That test changed the preparation step too. It cannot tell us how much came from the drive itself.

Use only seed 62101 on each of the three original gears. [Fix the rule](../configs/same-temperature.json) before measuring any additional branches. Take the **same saved coordinates and velocities** after heating at the original step, including the rim angle and angular velocity. Apply +1,000, −1,000 and zero pN nm for 1.5 ps with the thermostat off. Keep all 151 readings at 10 fs intervals. Each torque starts from the same state on that gear.

| Name | Step during heating (fs) | Step during drive (fs) | Observations |
| --- | ---: | ---: | --- |
| Original | 0.25 | 0.25 | [Earlier measurements](../reports/warm-rim.json) |
| Half | 0.25 | 0.125 | Three new drives per gear |
| Quarter | 0.25 | 0.0625 | Three new drives per gear |
| Reheated | 0.125 | 0.125 | [Earlier step check](../reports/warm-rim.json) |

Compare Original → Half → Quarter to isolate the drive step. Half → Reheated changes only the preparation at the common 0.125 fs drive step. The sum of the signed changes from Original to Half and from Half to Reheated must equal the earlier change from Original to Reheated. The step during preparation can affect the full state even when the random kicks are coupled.

## What to check

* Measure the change of the late angle at each load and of the half difference of the two signed readings. Keep the maximum absolute angle change over the whole trace as well. Angles here are displacements from the appropriate starting angle.
* Keep the original energy diagnostic for both loaded runs at each step. Compare the largest absolute sampled difference in energy imbalance from the unloaded twin with the magnitude of the mean window work. Keep the peak energy imbalance over **all integration steps** separate from this comparison of sampled differences.
* Check whether any predictions from the [single-trace observers](torque-reading.md) change. List the three gears separately. Score a stopped trace as a failure and retain every available sample. A missing comparison gives no evidence of stability.

Each new drive gets a fresh force engine. Repeat every drive in reverse order from an independent process on the Spark, comparing both samples and endpoint bytes. Recompute the internal forces and energy from final coordinates. A complete pass adds 324,000 integration steps, followed by another 324,000 for the repeat.

These are three selected starting states from a published diagnostic. The results can expose timestep dependence. They cannot establish equilibrium, quantify the detection rate in a new sample or validate the force field.

## Reproduce the drive comparison

Use the [thermal build](warm-rim.md#reproduce-the-controls-and-trajectories) with both original passes available. Set `STARTS` to their parent folder, so that `$STARTS/warm-rim` contains `measure` and `repeat`. The runner also needs the same original static geometries there. Use `--library` for a nondefault serial LAMMPS location. Give `RUNS` a fresh path for all three gears.

```sh
script=scripts/workshop/thermal_repeat.py
python "$script" inspect --starts "$STARTS"
for gear in stock lighter reinforced
do
    for stage in measure repeat
    do
        python "$script" "$stage" --gear "$gear" --starts "$STARTS" --root "$RUNS"
    done
done
python "$script" verify --starts "$STARTS" --root "$RUNS"
python "$script" score
```

Use `record` before `verify` for a fresh report and sample file. The last command recomputes the scores and changes from scalar samples without invoking the force engine. The [reader](../src/atompile/same_temperature.py) checks the initial state identity, timing, work, energy accounting and previous decisions. `inspect` recalculates the first energy and forces before any new integrations.
