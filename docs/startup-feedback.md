# Can a brief speed correction start a lighter gear?

[Increasing torque gradually](torque-rise.md) left all 16 misses on the six-carbon repair of Cut 34. When the input wheel is spinning ahead of its partner, what happens if we ease off the motor **just during startup**? This could limit an impact without delaying the full drive for an entire turn. The wheel starts from its original unloaded position without the [positioning fixture](start-angle.md).

## Hand control back after two tooth pitches

Normalize each shaft’s angular speed by its own signed target speed. At target, both fractions equal one even though the gears turn in opposite directions. Call these fractions `u` on the input and `v` on the output. Every 0.5 ps from release through 83.5 ps, set the motor to

`535 × clip(1 + v − u, 0, 1)` pN nm in the commanded direction.

When the input is running ahead by 30 percentage points, supply 70% of full torque. If the two wheels keep pace, use full torque. This command can never brake the input or exceed the original 535 pN nm. Hold the same command through both impulses of every time step. At **84 ps**, the nominal time for two pitches, switch to full torque for the remaining 588 ps. The output drives the same viscous brake rated at 1,070 pN nm at target speed. The shafts stay fixed in space.

## What we tried before choosing the rule

We used only **Cut 33** for development. All three starts used 5 fs steps. First we tried keeping feedback on for the entire 672 ps. At position 0 in reverse the rule above reduced peak support force from 10.48 to 4.03 nN, but the output speed in the second half fell from 92.24% to 81.25% of target. The minimum is 90%.

Turning off feedback after 84 ps produced these exploratory results. The last column reuses the commands from the first row, with the appropriate direction on each start.

| Cut 33 | Full motor | First 84 ps under feedback | Replay position 0 reverse |
| --- | --- | --- | --- |
| 0 reverse | Fail | Pass | Pass |
| 0 forward | Pass | Pass | Pass |
| 2 forward | Fail | Pass | Fail |

We also tried corrections proportional to input speed error, weaker and stronger responses, a mix of the two speeds, and cutoffs of 42, 126 and 168 ps. The 42 ps cutoff missed both previously failing starts. Several other choices also rescued both. We selected the simple relative-speed rule with the shortest successful cutoff among those tested. The three development starts share the test gears’ exterior teeth. Exclude Cut 33 from all scored comparisons.

## What would show that the readings matter?

The [protocol](../configs/startup-feedback.json) compares five commands on Move 42, Free 92 and Ring 94. These have different interiors and share the same contact surfaces.

| Command | First 84 ps | Information needed |
| --- | --- | --- |
| Step | Full torque | Direction |
| Live | Read both shaft speeds every 0.5 ps | Direction, time and speeds |
| Frozen | Replay the 168 commands from Cut 33, position 0 reverse | Direction and time |
| Mean | Use the mean of the 168 commands | Direction and time |
| Reversed | Play the same commands in reverse time order | Direction and time |

Frozen, Mean and Reversed supply equal angular impulse over a complete start. Their work can differ. Use the 5 fs development tape at both integration steps. A different signal on each new launch is allowed only for Live. The simulated controller has perfect, instantaneous readings and consumes no energy itself. Any real sensor or controller would add its own requirements.

Compare **Live against Step on Move 42** first. Count the same starts passing at both 5 and 1.25 fs. A start must meet the [mechanical limits](service-motion.md) for speed, ratio, support, clearance, phase and energy. Sum positive motor work and any drop in stored energy against an 80 eV budget. Calculate work from torque times actual rotation. Preserve individual wins and losses, positions working both ways and the average torque counting failures as zero. Report a torque floor only on complete coverage. Reuse the other 96 starts unchanged. A combined pass requires those and the eight earlier static tests too.

Compare Live against Frozen to test the need for a response to each new start. Compare Frozen with Mean and Reversed to test timing. Report all five methods on all three drawings whether they help or hurt. Repeat all **960 launches** in reverse task and method order on the Spark and compare the complete records including trajectory digests. These short, rigid simulations leave flexibility, wear and sensing costs open.

## What the calibration signal does

On Cut 33 the [development recording](../reports/startup-signal.json) contains 75 half-picosecond intervals at full torque, 10 with the motor off and 83 at intermediate values. Its mean over the first 84 ps is 397.696 pN nm. Including the rest of the launch, Frozen, Mean and Reversed supply **96.792%** of the impulse of an uninterrupted motor.

At position 2 forward in the development test, the peak was 4.659 nN with Live and 9.196 nN with Frozen. This example motivated testing the two commands on the other drawings. Two runs of the calibration produced identical signals, trajectories by digest and signed work accounts on the Spark.

## Did the speed readings help?

**All 32 starts on each gear passed with live feedback.** The [paired results](../reports/startup-feedback.json) count a start only if it passed at both step sizes. With full torque from rest, exactly one direction worked at each opening. Feedback kept those 16 and recovered the other 16 on every gear. All three reached 128 of 128 with the other 96 starts unchanged.

| Gear | Step | Live | Frozen | Mean | Reversed | Worst shaft load with Live, nN | Lowest mean torque with Live, pN nm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Move 42 | 16 | **32** | 27 | 25 | 18 | 4.76 | 920.60 |
| Free 92 | 16 | **32** | 26 | 25 | 16 | 5.63 | 924.47 |
| Ring 94 | 16 | **32** | 30 | 24 | 16 | 5.81 | 915.93 |

The last two columns take the worst value over the 32 cold torque starts and both step sizes. The torque floor also holds when we include the other 96 starts. None of the three fixed schedules matched Live. Timing mattered even at fixed impulse. Playing the development signal backwards gave up most or all of the advantage over Step.

**Move 42 traded some output for gentler starts.** Its largest shaft load fell from 10.78 to 4.76 nN. Across the 16 starts that passed both Step and Live, the mean brake torque fell from 974.64 to 961.13 pN nm at 1.25 fs. The mean charged supply fell from 38.27 to 37.21 eV and brake work from 37.57 to 36.58 eV. Giving failed starts zero torque and taking the lower torque of the two step sizes on each success raised the 32-start average from 486.87 to 949.08 pN nm. That is a gain in coverage, with a cost on the original successes.

On the 27 starts shared with Frozen, Live delivered **9.27 pN nm more** on average at 1.25 fs. Timing alone explains some of the improvement. It does not explain all of it in these comparisons. Another fixed schedule could do better. The three gears share their outside shape, and we assume a controller with perfect readings and no delay.

All [960 records](../reports/startup-feedback.json.gz) matched when we reversed the order on the Spark. Each traversal used 322,560,000 steps.

## Repeat the startup test

Use the [workshop setup](../AGENTS.md#checks) with the same CAD and launch records as the [motor ramp test](torque-rise.md#repeat-the-comparison). The [runner](../scripts/workshop/startup_feedback.py) checks all source pins. Supply a fresh `RUNS` directory on a volume with 12 GB to spare. Run from the project root with each numerical library restricted to one thread per process.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
task=scripts/workshop/startup_feedback.py
python "$task" confirm
signal=$(python -c 'from pathlib import Path; from atompile.fetch import digest; print(digest(Path("reports/startup-signal.json")))')
python "$task" measure --signal "$signal" --root "$RUNS" --workers 4
python "$task" repeat --signal "$signal" --root "$RUNS" --workers 4
python "$task" verify --signal "$signal" --root "$RUNS"
python "$task" check --signal "$signal"
```

Run `control` before `confirm` only in a checkout without the signal. Use `record` before `verify` to create new outputs in a checkout without the measurement archive. The two traversals may resume. The last command regrades the stored summaries and action records without a new integration.

The [driver](../src/nanollm/workshop/startup_feedback.py) runs the [existing controller](../src/nanollm/transmission/governor.c) on just the first 84 ps for Live. It then starts from the original conditions and supplies those exact motor commands, followed by full torque. Before accepting the complete trajectory, it checks that every state up to the handoff matches the live trajectory and every command before the handoff agrees. The repeated prefix is a computational check. The motor runs for 672 ps in total.

In the [scorer](../src/atompile/startup_feedback.py) each travel entry contains the two signed speed fractions at the beginning of a command, its gain, forward travel and backward travel. Both distances are nonnegative angles in radians measured along or against the commanded direction. **Divide the gain by 1.5** for the fraction of motor torque. There are 168 half-picosecond entries before the handoff and one for all remaining travel. A run that stops early retains its partial travel. The scorer recovers impulse, signed and positive work, kinetic and contact energy changes, total and late travel, the mechanical decision and the supply charge.
