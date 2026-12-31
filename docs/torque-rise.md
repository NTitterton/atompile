# Can a gradual motor start keep the teeth from hitting too hard?

[Move 42](exchange-drive.md#did-the-six-carbon-repair-pass) passed all eight static checks and 64 of 64 speed-controlled starts. With a steady 535 pN nm motor, it failed **16 of 32 starts from rest**. Every failure exceeded the 8 nN shaft support limit. If coasting across the gap lets the driver build up too much speed before contact, applying less torque at first might help. It could also cost too much travel.

Use the same unloaded position for both directions. Keep the two shafts fixed in space and let both rotors accelerate. The [starting-angle experiment](start-angle.md) changes the follower position before launch. Here we change only the command sent to the motor. No measurement, feedback, fixture or knowledge of the current tooth position enters the command. The same drive magnitude applies in both directions.

## Match the time and the impulse

The [protocol](../configs/torque-rise.json) assigns **672 ps** to every start, including any wait. Set the input magnitude once every 0.5 ps, using the midpoint of each interval. Each setting lasts 100 steps at 5 fs or 400 steps at 1.25 fs. Apply the same torque in both half steps of the integrator. Increase the command linearly to 535 pN nm, then hold that value. Keep the original viscous brake rated at 1,070 pN nm.

| Command | Time at zero | Rise time | Time at full torque | Total impulse as equivalent ps at full torque |
| --- | ---: | ---: | ---: | ---: |
| Step | 0 | 0 | 672 | 672 |
| Wait 21 | 21 | 0 | 651 | 651 |
| Rise 42 | 0 | 42 | 630 | 651 |
| Rise 21 | 0 | 21 | 651 | 661.5 |
| Rise 84 | 0 | 84 | 588 | 630 |

All times are in ps. **Wait 21 and Rise 42 both supply 348,285 pN nm ps** of angular impulse to the input over a complete run. They can do different work. Work depends on how far the gear moves while each command is active. The wait releases the rotors immediately without applying motor torque for 21 ps. It gives the pair time to move under contact forces alone.

Compare **Rise 42 against Step on move 42** first. Also compare Rise 42 with Wait 21. The other two rise times are sensitivity checks. Keep all five results for step 33, Free 92 and Ring 94 as well. These are four different interiors with the same surface teeth.

## Count the tradeoffs

For each drawing take 16 tooth positions and two directions, forward and reverse. An individual start must pass at both time steps. Record the starts gained and lost, positions working both ways, mean braking torque on common successes and torque with failures valued at zero. A minimum delivered torque requires complete coverage. Keep the other 96 earlier starts unchanged when checking the full set of 128. An overall pass also requires all eight static tests.

Use the [same motion checks](service-motion.md) for time, travel, speed in the second half, ratio, support, clearance, phase and energy accounting. Charge the positive work supplied by the motor plus any drop in stored energy. Limit the total to 80 eV per start. For each distinct torque magnitude, record forward and backward rotation separately, in radians along the commanded direction. Multiply signed travel by the applied torque to recover net work. Count only forward travel to recover positive input. Do both calculations again from individual steps during simulation.

The [runner](../scripts/workshop/torque_rise.py) uses the existing [motor kernel](../src/nanollm/transmission/governor.c) with shaft translation disabled. Check the unit command against each earlier torque record. The [scorer](../src/atompile/torque_rise.py) also checks the endpoints, energy terms, peak readings and duration. Repeat the 1,280 attempts on the same Spark with the group and command orders reversed, including a digest of every full trace. A passing start covers only this short rigid simulation. Its score stays separate from the original steady motor and the prepared angle.

## Did the ramp prevent any failures?

**No.** The [measurements](../reports/torque-rise.json) give the same 16 successes and 16 failures from rest for every command on every drawing. Both integration steps agree on every pass decision. Each tooth position works in exactly one direction. Positions 2, 5, 10, 11 and 13 work in reverse. The other eleven work forward. With 96 earlier passes included, all four drawings stay at **112 of 128**.

For move 42, the following table uses the lower of the two mean braking torques for each passing start. The peak force is the worst shaft reaction across **all** starts and both steps. The last column spans the times when individual failed runs reached their own peak reaction. Time zero is release, including for Wait 21.

| Command | Mean on 16 passes, pN nm | Mean with misses scored zero, pN nm | Worst reaction, nN | Range of peak times on misses, ps |
| --- | ---: | ---: | ---: | ---: |
| Step | 973.73 | 486.87 | 10.78 | 43.48–141.15 |
| Wait 21 | 946.48 | 473.24 | 12.29 | 63.67–147.66 |
| Rise 42 | 943.47 | 471.74 | 10.53 | 66.98–113.89 |
| Rise 21 | 958.35 | 479.17 | 10.33 | 57.52–103.62 |
| Rise 84 | 905.75 | 452.88 | 12.45 | 92.52–127.77 |

Rise 42 delivered **30.26 pN nm less** than Step on the same successful starts and **3.01 less** than Wait 21 at equal impulse. The lower peak force compared with Wait 21 never brought a failing start under 8 nN. Even the smallest peak among Rise 42 failures was 8.82 nN. At 1.25 fs, the clearance check failed on seven of those sixteen starts and the late speed check also failed once. No start exceeded the 80 eV budget.

Every peak on a failed move 42 start came **after the motor reached full torque**, even for Rise 84. Peak time alone does not identify the first contact or the first overload. The longer ramp actually raised the largest reaction relative to Step. With the same Step command, [preparing the follower angle](start-angle.md#did-one-angle-work-in-both-directions) passed all 32 starts. The distinction matters if an assembly can be aligned before the motor starts.

The [compressed records](../reports/torque-rise.json.gz) include peak times, travel, work and trace digests. The Spark reproduced all 1,280 attempts in reverse order, 430,080,000 integration steps per traversal. This compares five predetermined commands on shared tooth surfaces. Another command or feedback control remains an open question.

## Repeat the comparison

Use the [workshop build](../AGENTS.md#checks) and the same source drawings as [Start Angle](start-angle.md#reproduce-the-setup-and-the-launches). First compare the playback route with the original constant motor on two complete trajectories. Give `RUNS` a fresh path. Each traversal can resume completed groups.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
task=scripts/workshop/torque_rise.py
python "$task" control
python "$task" measure --root "$RUNS" --workers 4
python "$task" repeat --root "$RUNS" --workers 4
python "$task" verify --root "$RUNS"
```

Use `record` before `verify` when creating new outputs. Use `check` to regrade the compressed measurements and the fixed controls without running the integrator. This still rebuilds the starting drawings.
