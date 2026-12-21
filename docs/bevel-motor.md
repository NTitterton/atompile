# How much torque does the corner drive need?

The [bevel pilot](bevel.md#did-the-pilot-survive-a-smaller-time-step) held the input gear to an exact speed. Maintaining that speed for one of the successful launches required peak torque nearly **20 times the load**. Could a weaker motor let the gear slow down briefly, get through the same contact and still hit a useful rate?

Keep the 10,092-atom reference installation with both bearings shifted outward 1.375 Å. Let **both angles** respond to the forces. Use a rotationally symmetric inertia on the drive only where specified. A multiplier of one means the stock assembly. Larger values stand in for an ideal balanced flywheel. The support model still guides both shafts perfectly.

## Bound the motor

The [motor](../src/nanollm/bevel/motor.c) measures its own angular speed and holds constant torque between readings. Divide speed by the signed nominal rate. Subtract this fraction from the target and multiply by the gain. Add the bias, clamp the result between zero and the limit, then multiply by the signed nominal load. The target is one in a warm launch. In a cold launch it rises linearly from zero to one over the first pitch. The bias is always present. The load opposes the output velocity with viscous torque. The controller cannot brake or recover energy.

Use the same [mesh and bearings](bevel.md#which-interactions-matter) as in the prescribed-speed measurement. Split each step into two angular kicks with a drift between them. Apply the viscous decay exactly at the midpoint of the output drift and charge the kinetic energy removed to the load. Use the same motor command for both kicks within a step. For each guide reaction take the more demanding of the two accelerations at a change of command. Extra balanced inertia adds no eccentric force.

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

## Reproduce the measurements

Use the same checkout, compiler and host for the [measurement sequence](../scripts/bounded_bevel.py). Completed rows are reusable. The archive check can run on another host.

```sh
python scripts/bevel_motor_check.py --verify
python scripts/bounded_bevel.py --measure --workers 2
python scripts/bounded_bevel.py --verify
python scripts/bounded_bevel.py --read
```
