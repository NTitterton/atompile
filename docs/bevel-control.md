# Can the same machine start and run with a smaller motor?

[Build 1858](bevel.md#which-installation-goes-forward) worked well under prescribed motion. Holding that motion can take over twenty times the nominal load. Its controller now has to do four jobs with a hard **2× torque cap**. Start from rest in both directions and continue from nominal speed in both directions. Two competing designers can change the mounting and the feedback law. Each submits one fixed machine for every installation.

The [protocol](../configs/bevel-control.json) uses the completed prescribed-speed game and the [nominal examples](bevel-motor.md#what-happened-at-the-pilot-mounting). We registered it before the randomized motor trials. The earlier impulse peaks motivated the test. The pass conditions and energy accounting stay fixed.

## What can the designer change?

Take a nine-point grid around the chosen mounting. At each point try nine controllers. This gives 81 programs, numbered from zero with gain changing fastest. Retain the drive tube rotation of 1/16 turn, original output tube angle and zero lateral offset.

| Parameter | Choices | Baseline |
| --- | --- | ---: |
| Input shift in Å | 1.500, 1.625, 1.750 | 1.625 |
| Output shift in Å | 1.000, 1.125, 1.250 | 1.125 |
| Torque bias in multiples of the load | 1, 1.25, 1.5 | 1.25 |
| Gain on fractional speed error | 2.5, 5, 10 | 5 |

Both gears respond to the [finite motor](bevel-motor.md). Use the measured input speed every 0.5 ps and add no inertia. The command is `signed_load × clip(bias + gain × fractional_speed_error, 0, 2)`. A cold start ramps the target during the first tooth period. Allow an extra half period for the same requested travel. Score every launch by the fraction of charged input reaching the load, set to zero for any failure. For one installation, give 75% of the weight to the worst of four launches and 25% to their mean. Count a complete success only if **all four** pass.

## How do the two designers learn?

1. Run all 81 programs on the same 16 installations at 10 fs. Keep all 5,184 launch summaries, including interruptions. The two designers receive identical observations of the full table.
2. Run 8,192 rounds of simultaneous exponential weights. A tester spreads a quarter of its mass evenly over all 16 installations and the rest evenly across two it chooses. The designer can randomize over the 81 programs, and the tester over 120 pairs. Keep the four programs with highest average probability. The comparison designer keeps the four with the highest arithmetic mean on the same 16 installations.
3. Qualify each list on 16 new installations at 5 fs. Maximize half the mean plus half the average of the worst four installations. Both lists get four candidates and the same selection rule. If the designers choose the same program, the measured difference between them is exactly zero. Freeze both choices before making any test measurements.

The training loop uses full information from a small physical grid. No transformer inference or gradients enter this comparison. The output at deployment is a fixed program. Its feedback law can respond to speed error but does not observe the installation errors.

## What would count as an improvement?

Use 64 further installations at 5 fs. The primary quantity is the **change in mean four-launch utility** from the untuned baseline, program 40, to the game choice. This measures joint tuning. The comparison with the mean designer tests the contribution of playing against a tester. Report differences alongside paired 90% intervals from 8,192 resamples of installations, preserving all directions, starts and competing choices. The installation sets are distinct from those of both earlier bevel studies.

Freeze the motor at its baseline setting while retaining the chosen geometry, then do the converse. Also check build 1858 with the original controller and a cap of three times the load, program 81. Measure each distinct program only once per condition. Compare work on common successes separately from credit, saturation and speed. The comparison concerns delivered mechanical work in a rigid simulation with ideal guides and a viscous load. Electrical losses and the cost of feedback are outside the model.

For the first eight test installations repeat all programs at 2.5 fs. Compare three uninterrupted turns at 5 fs for the game choice and baseline, matching the complete one-turn trajectory hash including the cold ramp. This comparison can include early stops.

## Reproduce the schedule

Run from the repository in the project environment with a C compiler. A stage without options prints the plan without starting any simulation. The next stage reads the preceding choice. Validation and test use that choice verbatim.

```sh
python scripts/bevel_control.py train
for stage in train validation test repeat duration
do
    python scripts/bevel_control.py "$stage" --workers 4
    python scripts/bevel_control.py "$stage" --verify
    python scripts/bevel_control.py "$stage" --read
done
```

Use a new working directory for a fresh campaign, keeping the configuration files and the reports from the earlier bearing study. Each archive binds the simulator sources, schedule, choice, compiler settings and ordered measurements. With the archives in hand, use `--read` alone to recover the grades and selections on another CPU.

After all five stages, run `python scripts/bevel_control_results.py` and then repeat with `--verify`. The output CSV has a row per measured launch on the three test panels. A space-separated list records every role played by that program. The four rows at one installation share one utility and one complete-success flag. Keep them together when estimating uncertainty.
