# How much torque does the corner drive need?

The [bevel pilot](bevel.md#did-the-pilot-survive-a-smaller-time-step) held the input gear to an exact speed. Maintaining that speed for one of the successful launches required peak torque nearly **20 times the load**. Could a weaker motor let the gear slow down briefly, get through the same contact and still hit a useful rate?

Keep the 10,092-atom reference installation with both bearings shifted outward 1.375 Å. Let **both angles** respond to the forces. Add an ideal balanced flywheel to the drive only where specified. A multiplier of one means the stock assembly. Larger values multiply the drive’s moment of inertia. The support model still guides both shafts perfectly.

## Bound the motor

The [motor](../src/nanollm/bevel/motor.c) measures its own angular speed and holds constant torque between readings. Divide speed by the signed nominal rate. Subtract this fraction from the target and multiply by the gain. Add the bias, clamp the result between zero and the limit, then multiply by the signed nominal load. The target is one in a warm launch. In a cold launch it rises linearly from zero to one over the first pitch. The bias is always present. The load opposes the output velocity with viscous torque. The controller can reduce its command to zero. It cannot command torque in the other direction. There is no energy recovery during backward motion.

Use the same [mesh and bearings](bevel.md#which-interactions-matter) as in the prescribed-speed measurement. Split each step into two angular kicks with a drift between them. Apply the viscous decay exactly at the midpoint of the output drift and charge the kinetic energy removed to the load. Use the same motor command for both kicks within a step. At each change of command, take the larger input guide reaction from just before and just after the change. Extra balanced inertia adds no eccentric force.

The [independent integration](../scripts/bevel_motor_check.py) uses direct rotor and tube contacts in place of the bearing interpolants. Across four 100-step prefixes with both signs, cold and warm starts and a 0.05 ps update interval, the [largest angle discrepancy](../reports/bevel-motor-check.json) was below 7.2 × 10⁻¹¹ radian. Both macOS and Linux passed. This short check does not establish long-run convergence.

## Keep the energy accounts separate

Calculate motor work from held torque times the actual input angle increment. Sum the positive increments for the cost. Also charge any net decrease in stored potential and rotational energy. The balance check compares **signed** motor work with work reaching the load plus change in storage. The ratio uses the full driven interval. Give zero credit to a failed launch.

A work fraction near one in this idealized system is easy to misread. There is no loss to a gearbox housing, lubricant or electrical drive in these equations. With strictly positive motor work and a net drop in stored energy, conservation alone brings the fraction to one within integration error. A stalled machine can also show a large ratio. The primary question concerns the ability to meet the requested travel and force limits.

## Freeze the comparison

Constant torque at the nominal load stalled in both directions in a 36 ps, 810 pN nm pilot. A feedback gain of five with a cap at twice the load improved travel but missed the target. Adding inertia helped. Increasing the bias and the torque limit also produced promising launches at stock inertia. We used these exploratory results to choose the [new test](../configs/bevel-motor.json). The choice is independent of the [bearing design game](bevel.md#can-the-bearings-and-gears-improve-together).

| Setting | Bias | Gain | Limit | Input inertia | Update, ps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 1.25 | 0 | 3 | 1 | 0.5 |
| Feedback | 1.25 | 5 | 3 | 1 | 0.5 |
| Tighter limit | 1.25 | 5 | 2 | 1 | 0.5 |
| Slower updates | 1.25 | 5 | 3 | 1 | 2 |
| Extra inertia | 1.25 | 5 | 3 | 8 | 0.5 |

For a pass require [all original mechanical checks](bevel.md) and add four speed tests. Each shaft must cover the requested signed travel within 5% and sustain the requested mean speed within 5% during the second half. A failure in either direction makes the installation fail the paired test.

- The ten nominal examples repeat five controls in both directions at 5 fs. They give no fresh evidence of generalization.
- The **primary comparison** uses 32 new installations at 5 fs. Change mounting errors, launch phase, shaft clock, speed and load together. Compare the fraction passing in both directions with feedback versus fixed torque. Keep each installation intact when resampling 8,192 times. Report the 5th and 95th percentiles.
- Use the other three controls to vary the torque ceiling, the reading interval or the inertia separately. Compare measured delivery on common passes and paired service including failures. Treat torque, energy and contact peaks as diagnostics.
- Repeat the first eight installations at 2.5 fs. Test cold starts and three consecutive warm turns separately at 5 fs for fixed, feedback and extra inertia. Check that the one-turn trajectory is the exact prefix of its three-turn continuation, including every applied command through that interval.

This is a test of a simple control law on one pair of rigid gears. Actual bearings, flexure, temperature, actuator bandwidth and achievable torque remain open questions.

## Try the motor on a CPU

The following command runs one warm turn in each direction. Open `drive.html` in the output folder and switch to **Motor torque**. At the beginning the drive supplies 1.25 times the nominal load. It increases torque when the input slows and reduces it, sometimes to zero, when the input runs fast. The gear itself can still reverse under the contact forces.

```sh
nanollm bevel artifacts/feedback --motor feedback --dt-fs 5
nanollm bevel artifacts/constant --motor fixed --dt-fs 5
nanollm bevel artifacts/custom --motor feedback --cap 2.5 --gain 4 --interval-ps 1 --cold --refine
```

Choose `fixed`, `feedback`, `limited`, `slow` or `inertia` from the experiment, or `nominal` and `pilot_inertia` from the pilots. The [presets](../configs/bevel-motor.json) give the exact settings. Override any of `--bias`, `--gain`, `--cap`, `--inertia` and `--interval-ps` when a torque preset is active. The default is still prescribed speed. The update interval rounds to the nearest whole step with at least one step. Read the actual stride and step from `result.json`.

Each `launch-N.npz` has the same fields as the [speed experiment](bevel.md#run-a-launch-on-a-cpu) and two additional arrays. `input_rad_ps` gives the measured angular rate. At row `i`, `motor_torque_ev` gives the command from that sample to the next, measured in eV per radian. The endpoint stores zero. The replay shows the last applied command at the endpoint. It preserves every change for these examples and flags downsampling when more than 900 changes occur.

```python
import numpy as np

with np.load("artifacts/feedback/launch-1.npz", allow_pickle=False) as run:
    drive = run["motor_torque_ev"][:-1] * np.diff(run["input_rad"])
    net = drive.sum()
    positive = np.maximum(drive, 0).sum()
    print(net, positive, run["load_work_ev"][-1])
```

## What happened at the pilot mounting?

[Compare the ten launches](../examples/bevel/motor.html) offline. Each starts at speed and runs for 288 ps with a nominal load of 810 pN nm. The table shows **output travel as a fraction of a turn** and the highest magnitude of the applied torque across the pair. The [numbers](../reports/bounded-bevel-examples.json) use 5 fs steps, 57,600 per launch.

| Controller | Forward | Reverse | Peak torque, pN nm | Passes |
| --- | ---: | ---: | ---: | ---: |
| Steady nominal torque | 3.46% | 0.51% | 810 | 0/2 |
| Steady 1.25× bias | 89.53% | 0.77% | 1,012.5 | 0/2 |
| Feedback at stock inertia | 101.16% | 100.98% | 2,430 | 2/2 |
| Feedback with a 2× cap | 97.95% | 92.93% | 1,620 | 1/2 |
| Pilot with 8× inertia | 96.79% | 96.71% | 1,620 | 2/2 |

The 2× cap illustrates the importance of counting the whole run. The reverse launch ended at a mean speed of **100.59%** of target over the second half, but it fell behind early and never made up the distance. The 8× pilot uses a bias of one, a gain of five and a cap at twice the load. It differs from the extra-inertia control in the 32-installation test.

Run `python scripts/bevel_motor_view.py --measure --out motion.html` from the checkout to rebuild the comparison. The script checks the new trajectories against the nominal record.

## How often did the reference drive meet the target?

With feedback at three times the load, **30 of 32** installations passed both directions. With the fixed command none did. The [paired change](../reports/bounded-bevel.json) was +93.75 percentage points, with a 90% bootstrap interval of +87.5 to +100. These two controllers differ in both how and how much torque they apply. The comparison does not isolate the value of sensing alone.

| Motor on reference build 1280 | Both directions out of 32 | Launches out of 64 | Output travel | Late speed | Commands at cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed at 1.25× load | 0 | 0 | 19.48% | 17.32% | 0.00% |
| Feedback up to 3× | 30 | 62 | 100.87% | 102.55% | 2.08% |
| Feedback up to 2× | 5 | 32 | 93.53% | 98.39% | 30.90% |
| Feedback every 2 ps | 0 | 0 | 99.13% | 107.33% | 27.13% |
| Feedback with 8× inertia | 25 | 57 | 101.34% | 102.91% | 0.00% |

Travel and late speed are means as fractions of the target. Late speed refers to the output in the second half. The last column averages the fraction of sampled commands that reached the cap in each launch. The [launch table](../reports/bounded-bevel.csv) preserves individual verdicts.

Two effects stand out. With the tighter cap, the output often got up to speed too late. It missed the travel target in **27 of 32** reverse starts. With slower updates, mean travel came close to target, but 63 of 64 launches exceeded a guide force limit. Averaging the motion hides this failure.

Halving the step on the first eight installations left all 80 verdicts unchanged. The list of failed checks changed for seven slow-update launches. With the standard feedback, all eight passed both ways over three turns. Six passed both ways from rest. In the primary one-turn run the two failures were forward starts with excessive guide reaction. One also breached the clearance limit.

## Reproduce the measurements

Use the same checkout, compiler and host for the [measurement sequence](../scripts/bounded_bevel.py). Completed rows are reusable. The archive check can run on another host.

```sh
python scripts/bevel_motor_check.py --verify
python scripts/bounded_bevel.py --measure --workers 2
python scripts/bounded_bevel.py --verify
python scripts/bounded_bevel.py --read
```

Use the [paired analysis](../scripts/bounded_results.py) after verification. Every controller receives both signs of each installation. The gain and loss counts refer to installations passing both directions under just one controller. Mean travel on the full panel includes the distance reached before any early stop, while late speeds are available only when the run reaches its endpoint.

```sh
python scripts/bounded_results.py
python scripts/bounded_results.py --verify
```

## Does the chosen mounting still help with a smaller motor?

[Build 1858](bevel.md#which-installation-goes-forward) came from the bearing game with a prescribed input speed. In that game a stationary input tube affects motor effort and support forces but leaves the rotor trajectories unchanged. With torque control, even that tube can change the output path.

The [transfer plan](../configs/bevel-transfer.json) crosses four frozen designs with two existing controllers. The primary comparison is the gain in installations passing in both directions with feedback, **1858 minus 1280**, over 32 test installations at 5 fs. Use the same controller readings every 0.5 ps. Multiply nominal load by 1.25 plus five times speed error, clamped between zero and three. No extra input inertia. For a second comparison hold the command at 1.25 times nominal load. Subtract the fixed-torque gain from the feedback gain, keeping both designs and controllers on the same installation during each resample. Compare the training mean leader (1789) and the unrotated input tube (1856) as controls.

The [measurement script](../scripts/bevel_transfer.py) schedules 512 additional launches, reusing 192 from the original motor experiment. We fixed the choices before measuring the motor test cases. The prescribed-speed evaluation was already running. No results from it entered this choice. The first eight installations include step refinement on all designs. Repeat cold starts and three-turn runs for the selected and reference designs with feedback. Use the same solver build throughout. The first-turn trajectory hashes of the long tests must match the shorter runs.

```sh
python scripts/bevel_transfer.py
python scripts/bevel_transfer.py --measure --workers 2
python scripts/bevel_transfer.py --verify
python scripts/bevel_transfer_results.py
python scripts/bevel_transfer_results.py --verify
```

The last two commands require the verified original motor measurements too. The [paired analysis](../scripts/bevel_transfer_results.py) records service, common successes, peak forces, control saturation, travel and dropped runs. Each bootstrap samples whole installations 8,192 times. Use the controller interaction to ask whether changing the design requires feedback to work. With an ideal viscous load and no explicit shaft friction, even a clear drop in failures would leave the question of real motor efficiency open.

## Which builds worked under finite torque?

The [matched comparison](../reports/bevel-transfer.json) gave **32 of 32** paired passes with feedback on build 1858. The reference reached 30. The difference of +6.25 percentage points has a 90% paired interval from 0 to +12.5. These are fresh installations for this comparison. They differ from those used in the [prescribed-speed test](bevel.md#did-the-selected-machine-improve-on-fresh-installations).

| Build | Paired passes with feedback | Largest guide force | Mean commands at cap | Output travel with fixed torque |
| --- | ---: | ---: | ---: | ---: |
| 1280, reference | 30/32 | 17.56 nN | 2.08% | 19.48% |
| 1858, selected | 32/32 | 14.99 nN | 0.65% | 115.31% |
| 1789, training mean leader | 32/32 | 15.26 nN | 0.67% | 118.42% |
| 1856, input tube unrotated | 32/32 | 15.29 nN | 2.32% | 33.60% |

The force and command columns use feedback. **None** of the 256 fixed-torque launches passed. With the same fixed bias, the reference usually fell short and the selected build overshot. Both controls in the bottom rows also passed every warm launch with feedback, so these data do not single out 1858 as the best design. With zero fixed-torque passes, the change in treatment effect equals the change between builds with feedback.

The two saved installations account for the gain in paired service, from 94.25% to 99.25%. The reference earned slightly higher service on all 30 installations where both worked. On 62 common launches, the fraction of work delivered to the ideal load slipped from 99.82% to 99.56%. The simulator omits losses that would matter for real motor efficiency.

The finer time step changed no verdicts or failed checks on 128 launches. Over three warm turns the selected build and reference both passed **8/8** in both directions. From rest each passed **6/8**, with just four passing on both builds. Build 1858 missed input travel on two forward launches. The reference missed late speed on three launches. The [per-launch data](../reports/bevel-transfer.csv) include the two controllers and all four designs.

## Can the program and mounting improve together?

The [two-times torque game](bevel-control.md) gives each entrant four chances to qualify a combination of feedback gain, bias and two mounting offsets. Every installation requires forward and reverse launches from both rest and nominal speed.
