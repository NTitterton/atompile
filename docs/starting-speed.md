# Why do reverse starts fail?

The [4:1 controller](feedback.md#did-live-feedback-improve-the-drive) passed 15 of 16 ordinary starts and none of eight reverse starts. Those commands differ in four ways. Reverse uses a negative command, starts motionless, begins in an unloaded contact and uses a lower bias gain. A comparison of those two cells alone cannot tell whether the teeth work better in one direction.

## Separate direction, seating and speed

Keep the existing 198,230-site assembly, input speed feedback and the positive command's bias gain of 1.4. Control both signs at the same 150 ps per pitch and load magnitude of 1,620 pN nm. Rerun each of the nine familiar development installations, keeping the tooth, misalignment and contact scale fixed. The [plan](../configs/starting-speed.json) crosses three choices on every installation.

| Factor | First condition | Second condition |
| --- | --- | --- |
| Command on the input shaft | Positive | Negative |
| Starting speeds | Both shafts at rest | Both at their signed target speeds |
| Initial engagement | Seat with zero external torque | Seat against the signed design load |

The second seating method uses exactly the phase that balances the nominal load at the chosen angle. It can also start at rest. The drive always uses the same viscous load after release, so torque opposing motion is initially zero at rest. In the other mixed condition the wheels start spinning at an engagement found while unloaded. These are diagnostic initial conditions. Neither scheme simulates an actuator preparing or spinning up the rotors.

Give all conditions the same 4.8 ns. Use the [published gates](radial.md#release-both-constraints), including the same clearance, phase, speed and energy checks. Count a stall when the magnitude of the average signed speed fraction in the second half falls below 1%. Charge every decrease in stored energy along with positive input work. For sensitivity, charge the full cost of starting kinetic energy in place of its net drawdown, with no additional credit for motion at the end. No energy recovery is assumed. Compare a 10 fs time step with 5 fs. Treat these as repeated measurements on a development panel.

The [two-direction game](bidirectional.md) keeps both initial speeds at zero and changes the layout.

## What changed the outcome?

**Direction mattered most.** At 5 fs, the positive command passed 30 of 36 launches. The negative command passed six. The load received 68.20% versus 14.21% of supplied work on average, counting failures as zero. Those 36 trials in either direction reuse nine development installations. Each row below has the same nine starts.

| Seating | Initial speed | Positive passes | Positive delivery | Negative passes | Negative delivery |
| --- | --- | ---: | ---: | ---: | ---: |
| Free | At rest | 7 | 62.13% | 0 | 0.00% |
| Free | Moving | 6 | 55.54% | 2 | 19.22% |
| Loaded | At rest | 9 | 80.25% | 2 | 18.40% |
| Loaded | Moving | 8 | 74.87% | 2 | 19.22% |

**The dominant failure was tooth phase.** Of the 30 reverse failures, 24 failed only the 0.30-tooth bound and two more also failed the late speed check. Those 26 peaked between 0.306 and 0.347 tooth. All stayed below 7.82 nN and above 0.691 on the clearance scale. The other four were two stalls and two support failures. Both command signs had two stalls, all from rest with free seating. None of the positive runs exceeded the phase limit. This gives a reason to test opposed tracks in the [next game](bidirectional.md).

**Seating helped more than initial speed.** Switching to loaded seating gained six passes and lost none in 36 pairs. Mean delivery rose by 13.96 percentage points. Starting in motion gained four passes and lost four, for a mean gain of 2.02 points. With the entire startup kinetic energy charged, that gain fell to 0.48 points. The gap between command signs was still 53.20 points. These comparisons do not include the cost of physically preparing a loaded seat.

All 72 paired grades agreed at 10 and 5 fs. The maximum absolute change in credited delivery was below 0.002 percentage point. Agreement on these installations is a numerical check on this comparison only.

### Reproduce the check

The [144 runs](../reports/starting-speed-runs.json.gz), [trial table](../reports/starting-speed.csv) and [paired results](../reports/starting-speed.json) cover 103,680,000 integration steps. Use the final command to verify the archived results on a CPU without integrating. Regeneration needs the [v1 inputs](../RELEASE.md) and [native kernels](../AGENTS.md#checks).

```sh
python scripts/starting_speed.py --workers 2
python scripts/starting_speed.py --verify
python scripts/starting_results.py
python scripts/starting_results.py --verify
```

### Where does an excursion start?

A peak alone does not tell us whether the phase bound is crossed early enough to explain a startup failure. Reintegrate each launch using its saved seating angle and initial speeds. Require that every original metric and controller action digest match before extracting a trace. Keep all boundary states at 1 ps intervals, including the terminal observation. For each interval, record the phase range, absolute peak location, first crossing, count of samples outside the limit and number of excursions beginning in it. Assign each integration step to the interval in which it ends. The terminal observation has no outgoing action.

```sh
python scripts/governor_trace.py --snapshot artifacts/tables/atompile
python scripts/governor_trace.py --verify
```

This diagnostic requires the original compiler output for bitwise trajectory replay. Its [tests](../tests/test_governor_trace.py) include an excursion that begins and ends between controller readings and one that continues through a boundary. The recorded gain is deterministic given the input speed. These paths can illustrate what happened under the chosen controller. Testing a changed gain requires another integration.
