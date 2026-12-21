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

The [two-direction game](bidirectional.md) keeps both initial speeds at zero and changes the layout. The [tooth alignment experiment](tooth-index.md) turns one output gear by whole teeth.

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

### How timing is counted

In the [event analysis](../scripts/governor_events.py), the first crossing is the first **integration step endpoint** beyond 0.30 tooth in either direction. The early band ends at 150 ps, one requested pitch. The middle band extends through 1,200 ps, the first requested driver turn. The late band covers the remainder through 4,800 ps. These times use the commanded speed. Actual shaft travel may differ. This diagnostic was added after seeing the grades and the first few replays.

An excursion is a continuous sequence of over-limit endpoints. It can cross a controller reading or be entirely invisible at the 1 ps sample interval. Count each onset, then subtract the number of intervals with an onset and an over-limit right boundary. At most the last new excursion in that interval can be visible there. Check this identity against the uncompressed step histories in [512 synthetic cases](../tests/test_governor_trace.py).

```sh
python scripts/governor_events.py
python scripts/governor_events.py --verify
```

## Read one control trajectory

The [Governor supplement](../cards/governor.md) is being built from these 144 launches. The index contains the installation, initial conditions and outcomes. A second table stores the boundary states plus the measurements from the next interval. All 4,800 commands have an observation on each side. The terminal observation has no command, indicated by a null value. The [reader](../src/nanollm/transmission/governor_data.py) verifies the signed speed fractions, sample times, action digest and feedback law. It only loads the selected paths into memory after verifying the file hashes.

```python
from nanollm.transmission.governor_data import Library
import os

trials = Library("artifacts/experiments/governor", sha256=os.environ["GOVERNOR_SHA"])
reverse = trials.episodes(load_pn_nm=-1620, speed="at-rest", dt_ps=0.005)
episode = trials[reverse[0]["id"]]
before, action, after = episode.transitions()
print(len(episode), before[0], action[0], after[0])
print(episode.info["failures"], episode.interval["over_count"].sum())
```

`before` and `after` contain driver and follower speed divided by their respective signed targets. The columns of `episode.state` are also available as observations at the indicated times. A controller can only see those at or before its decision. `episode.interval` contains measurements taken **after** the action. Do not condition a proposal on them. Identical settings always produce the same gain under this controller. A different gain requires a new simulation.

To build the local snapshot after the replay, use the [v1 rotor download](../RELEASE.md#download-selected-tables). The archive builder checks every value before and after serialization. The [independent reader](../scripts/check_governor.py) only needs a copy of the resulting dataset. It checks interval work using motor torque times angular displacement. It recalculates energy changes, reaction peaks, timing, seven failure criteria and both delivery measures without invoking the integrator.

```sh
python scripts/governor_package.py
export GOVERNOR_SHA="$(python -c 'import json; print(json.load(open("reports/governor.json"))["sha256"])')"
python scripts/check_governor.py artifacts/experiments/governor --sha256 "$GOVERNOR_SHA"
```

To inspect a complete archive offline, the [viewer builder](../scripts/governor_view.py) reads only the public tables. It groups 12 ps at a time and retains the lowest and highest phase values of every block. Use a slider to see individual controller readings within 64 ps of the first violation. For a launch within the limit, it centers that view on peak absolute error instead. The signed phase display keeps both limits exact when rounding.

```sh
python scripts/governor_view.py artifacts/experiments/governor --sha256 "$GOVERNOR_SHA"
```

## Try a new controller

Use the [Gymnasium environment](../src/nanollm/control_env.py) for active control. The [motor](../src/nanollm/transmission/controller.py) reads the initial conditions and the two geometry tables from the Governor dataset. Each action advances a live simulation by 1 ps unless a mechanical stop comes first. It computes fresh atom contacts and retains both angular velocities, shaft translation, stored work and the neighbor list when it pauses at a reading. This lets a policy respond to its own earlier decisions.

Install the `rl` extra and have a C11 compiler on the path. The first launch compiles [the stepping kernel](../src/nanollm/transmission/interactive.c) in a temporary directory. The 5 fs setting uses about 138 MB for the full motion history per active episode. The first example uses a 24-action limit so you can check a new controller quickly. Set `GOVERNOR_SHA` to the trusted manifest digest.

```python
from nanollm.control_env import GovernorEnv
import numpy as np
import os

with GovernorEnv.open(
    "artifacts/experiments/governor",
    sha256=os.environ["GOVERNOR_SHA"],
    index=0, seating="loaded", speed="at-rest",
    load_pn_nm=1620, dt_ps=0.005, max_actions=24,
) as env:
    speeds, info = env.reset(seed=1)
    while True:
        gain = np.clip(1.4 + 25 * (1 - speeds[0]), 0, 1.5)
        speeds, reward, terminated, truncated, info = env.step([gain])
        if terminated or truncated:
            break
    print(info["time_ps"], speeds, reward, info.get("result"))
```

The first sensor is driver speed divided by target driver speed. The second is the follower equivalent. A value of 1 means on target even for a negative command. A one-element continuous action sets motor gain in [0, 1.5]. The physical torque in pN nm is the signed load times 0.25 times the gain. The code above follows the original feedback law. To try a different policy, replace the gain calculation.

Omit `max_actions` to run until a physical stop or 4,800 readings. Intermediate rewards are zero. At termination the reward is delivered load work divided by charged motor work, counting failures as zero. `info["result"]` contains the mechanical grades and separate energy terms. Truncation before the physical end yields no terminal grade. The two speed readings omit the tooth angles, phase error and mounting loads. For a controller with a richer observation, open the motor directly.

```python
from nanollm.transmission.controller import Bench
import os

bench = Bench("artifacts/experiments/governor", sha256=os.environ["GOVERNOR_SHA"])
q = bench.requests(index=0, seating="free", speed="at-rest",
                   load_pn_nm=-1620, dt_ps=0.005)[0]
with bench.launch(q["id"]) as motor:
    before = motor.observation
    after = motor.step(0.8)
    print(before["phase_teeth"], after["phase_teeth"], motor.steps)
```

Use `motor.trace()` to copy the integration steps completed so far. Keep all episodes from a given installation together when fitting a policy. The nine installations supplied here were used in development.

To compare a varying sequence of gains against the original solver on your CPU, first build the reference kernels as in [the project setup](../README.md#try-it), then run

```sh
python scripts/check_controller.py artifacts/experiments/governor --sha256 "$GOVERNOR_SHA"
```

The optional `--archived` check also requires bitwise agreement with two complete saved launches. That extra check is specific to the original build. Differences in floating-point operations across hosts can accumulate over 960,000 steps.
