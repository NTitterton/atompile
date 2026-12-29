# How much torque actually reached the brake?

A brake setting of 925 pN nm means 925 pN nm **at the target output speed**. The simulator uses a viscous load. If the output runs slowly, the average resisting torque falls. A shaft can also deliver more energy to that brake by speeding up and slowing down than by steadily covering the same angle.

We [recovered the motion](../reports/brake-motion.json) for all 30,432 physical starts in [Mounting Repeats](mounting-repeats.md). All of them ran to the end. Many failed an operating requirement. These are repeated measurements on **training** installations. The calculations below add diagnostics without changing the pass criteria, scores or model inputs.

## What reached the output?

The table uses all 128 installations over 16 pitches at a maximum step of 1.25 fs. Each row covers 1,524 physical starts with both directions represented. The first number counts passes. All other measures in that row use the passing subset only.

| Input | Start | Passes | Mean torque as % of setting | Mean torque, pN nm | Power, nW | Share of brake work from speed variation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prescribed speed | In motion | 1,386 | 100.06% | 944.69 | 10.27 | 16.42% |
| Prescribed speed | From rest | 1,285 | 96.87% | 884.48 | 9.61 | 18.77% |
| Steady torque | In motion | 791 | 94.12% | 913.26 | 7.81 | 5.86% |
| Steady torque | From rest | 501 | 90.35% | 835.23 | 7.22 | 7.91% |

For each start, average over its entire duration, counting torque in the intended direction. The table gives the **median** of these per-start torques, torque ratios and brake powers. The last column divides total work from speed variation by total brake work. Each drive passes a different set of machines, so differences between rows can reflect which starts qualified.

For example, one [training installation](../reports/brake-trace.json) requested 751.90 pN nm. With the steady motor from rest, the forward start passed at an average 664.62 pN nm, while the reverse start failed at 642.85 pN nm. At prescribed speed and starting in motion, both passed at just over 752 pN nm. These are four starts on the same mounting at 1.25 fs.

A speed ramp from rest contributes to variation even if nothing goes wrong. Prescribed speed includes an extra half-pitch of time when starting from rest. Steady torque uses the same duration in both cases. Even among moving starts on a prescribed drive, 16.42% of brake work would disappear if the output traveled at its own mean speed. That work really did reach the brake. Its importance depends on whether the task rewards energy absorption or steady rotation.

### Why report both efficiency and reliability?

On the 791 passing steady-torque starts in motion, brake work divided by supply was 99.75%. The uniform-speed component was 93.91% of supply. Only 791 of 1,524 starts passed. Supply counts positive motor work plus any decrease in stored energy. These are ideal rigid simulations. They omit shaft compliance and internal losses inside either gear. The high fraction alone would give a misleading impression of the assembly.

### Does the timestep matter?

For all 3,048 torque starts, including failures, reducing the maximum step from 5 to 1.25 fs changed mean torque by a median absolute 4.56 pN nm. The 95th percentile was 32.98 pN nm. For the 1,129 starts that passed at both settings the corresponding differences were 0.46 and 11.29 pN nm. A [pass decision changed 315 times](mounting-repeats.md#what-changed-at-a-smaller-step). A benchmark should report uncertainty in the physical measurements alongside the number of starts that pass.

## Recovering torque from stored results

The [prescribed-speed](../src/nanollm/gears/trajectory.c) and [steady-torque](../src/nanollm/transmission/torque.c) solvers advance the output angle for half a time step, apply the brake, then advance for another half step. Use the sign convention where the intended output direction is positive. Let $h$ be the step size, $I$ the follower’s polar moment, $b$ the damping coefficient and $c=\exp(-hb/I)$. A step entering the brake at speed $v$ leaves it at $cv$. Over those two half-steps,

$$
\Delta\theta = h(1+c)v/2,\qquad J = I(1-c)v,\qquad
W = I(1-c^2)v^2/2.
$$

Here $J$ is the angular impulse delivered to the brake. Its ratio to the step angle is constant for the whole trajectory. Write $D=2I(1-c)/[h(1+c)]$. For net angle $\Theta$ over time $T$, the mean torque is $D\Theta/T$. The energy dissipation from a uniform speed with the same travel and duration is $D\Theta^2/T$.

$$
W_{\mathrm{brake}} = D\Theta^2/T +
Dh\sum_i (\Delta\theta_i/h-\Theta/T)^2.
$$

The second term is nonnegative. It includes acceleration, reversals and ordinary fluctuations around the mean. At a given energy, the desired net rotation matters. A purely oscillatory shaft can deliver brake work with zero mean torque.

The [reader](../src/atompile/brake.py) uses eV, ps and radians internally. One eV per radian is 160.2176634 pN nm and one eV per ps is 160.2176634 nW. It takes the signed travel from the recorded turns on the steady motor. On the prescribed drive it uses the ratio times the commanded output travel, $\pi/8$ radians per pitch for H16. The drag coefficient uses the nominal torque at the requested pitch rate. The reader refuses incomplete runs and work below the uniform-speed bound beyond roundoff.

## Reproduce the calculation

The first command downloads only the drawings, games and measurements from the public dataset. The two ends of each repeated comparison use the same installations, mountings, phases and start conditions. A candidate that has two action names appears once per physical start.

```sh
python scripts/workshop/brake_motion.py --download --verify reports/brake-motion.json
```

To compute one result from a full measurements row `r`, supply the follower moment about its shaft in Da Å². All Mounting Repeats actions use the same follower.

```python
from atompile.brake import measurement

if r["status"] == "completed":
    q = measurement(r, moment_da_a2=84611429.861578)
    print(r["admissible"], q["mean_torque_pN_nm"], q["power_nW"], q["variable_share"])
```

For another gear body, recalculate the moment. The reader expects the same S8–H16 tooth counts and damping law.

### Check against forces at every step

A separate [trajectory check](../scripts/workshop/brake_trace.py) takes the first training installation in the repeat set, number 4, and the corrected E mounting. It runs both drives in both directions from motion and rest at maximum steps of 20, 5 and 1.25 fs. It reconstructs the angular velocities immediately before and after each brake operation by undoing the contact torque updates. It then sums the angular momentum and kinetic energy transferred during those operations. The summation needs no drag coefficient.

Across 24 starts and 5,706,940 steps, the two calculations agreed to within $9\times10^{-11}$ pN nm on mean torque and $3\times10^{-12}$ nW on mean power. [The recorded comparison](../reports/brake-trace.json) matched a second full run on the same Spark. This checks the accounting within the integrator. It cannot validate the viscous model or remove sensitivity to timestep.

To repeat the force check, fetch the complete edition into a separate folder, build the production kernels and use the matching CPU stack. The script checks the original trajectories and build hashes exactly.

```sh
python scripts/download_experiments.py mounting-repeats
sh scripts/build-contacts.sh
python scripts/workshop/brake_trace.py --verify reports/brake-trace.json
```
