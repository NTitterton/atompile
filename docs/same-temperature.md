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

## How much came from the drive?

**Both the drive and the preparation mattered on the stock gear.** The earlier change of +7.215 millidegrees splits into +3.282 from the finer drive at fixed start, followed by +3.933 from reheating at that finer step. Halving the drive step again with the original start moved the reading **back** by 0.851 millidegrees. The result depends on which comparison we make. Each change describes one step along the specified path.

The reading in this table is half the difference between the late angles under positive and negative torque, in millidegrees. The late window runs from 1.11 to 1.50 ps. The last two columns add up to the earlier change, before rounding.

| Gear | Original | Half | Quarter | Reheated | Drive only, Half − Original | Preparation only, Reheated − Half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 26.069 | 29.351 | 28.500 | 33.284 | +3.282 | +3.933 |
| Lighter | 36.725 | 36.498 | 37.260 | 36.828 | −0.227 | +0.329 |
| Reinforced | 37.174 | 37.061 | 37.695 | 37.399 | −0.113 | +0.338 |

On the lighter gear the two effects nearly cancel. Its small earlier change of +0.102 hides a shift of +0.761 from Half to Quarter with preparation fixed. On the reinforced gear the shift at this last refinement is +0.634. Neither gear shows steadily shrinking changes in this reading.

### Would the observer notice?

None of the seven observers changed a sign decision across the four runs on any of these three states. Using just the late angle still gets **four of six signs**. Only Stock responds in both expected directions. At Quarter, the unloaded angle on the lighter gear drifts to −90.21 millidegrees. A positive push shifts it forward by 37.91 but leaves it at −52.31. On the reinforced gear the same push moves the reading from −57.30 to −19.72. An observer watching one run has no unloaded copy to subtract.

The largest change at any sampled time across all three loads was 15.51, 2.04 and 2.07 millidegrees respectively for Stock, Lighter and Reinforced from Original to Half. For Half to Quarter the maxima were 6.77, 1.54 and 2.83. The [comparison file](../reports/same-temperature.json) gives separate late and peak changes for each load.

### Did smaller steps resolve the energy warnings?

**Four of the six loaded runs still drew warnings at Quarter.** Both signs on Stock and the positive side on each of the other gears exceeded the comparison work. On Stock under negative torque, even the finest drive had a peak sampled imbalance difference of 8.85 meV against 1.98 meV of mean work in magnitude. The sign happened to be correct. A stable sign gives little assurance about the size of this signal.

| Drive | Warnings among six loaded runs | Largest sampled imbalance difference from zero load (meV) | Largest absolute imbalance at any step, including zero load (meV) |
| --- | ---: | ---: | ---: |
| Original | 6 | 47.42 | 53.85 |
| Half | 4 | 26.89 | 17.87 |
| Quarter | 4 | 11.01 | 10.76 |
| Reheated | 5 | 23.92 | 19.49 |

Differences can exceed the largest individual imbalance when two errors have opposite signs. Each warning compares two samples at the same time. The last column instead tracks one trajectory at a time over all integration steps.

All 18 new drives finished. Repeating the 324,000 steps on the same Spark in reverse order within each gear reproduced the [samples](../reports/same-temperature.json.gz) and endpoints exactly. Fresh force evaluations at the endpoints reproduced internal energies exactly and differed by less than 1.2 × 10⁻¹⁴ eV/Å in force. This checks recording and repeatability. The remaining numerical uncertainty matters for interpretation.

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
