# How often does a starting gear need a speed reading?

A [brief reaction to a speed difference](startup-feedback.md#did-the-speed-readings-help) rescued every missed start on three gears. It used an update every 0.5 ps. A working mechanism would have to sense the speeds and adjust the motor quickly. Can it get away with **six readings of each shaft**?

## Try seven motor commands

Start both wheels from rest with full torque. Read both signed speeds as fractions of target at 12, 24, 36, 48, 60 and 72 ps. At each reading, compare the input fraction `u` with the output fraction `v`. If the driver runs ahead by 30 percentage points, take 30% off full torque for the **entire next 12 ps**. More generally, set the torque in pN nm to

`535 × clip(1 + v − u, 0, 1)`

in the requested direction. At 84 ps turn the full motor back on. End the measurement at 672 ps. The zero speeds at release and the timed handoff need no readings. This gives seven startup commands from six measured speed pairs.

The [primary test](../configs/sparse-feedback.json) is whether **Move 42 still passes all 32 starts** under steady torque from rest with these settings. Both integration steps must pass on the same start. Keep all previous motion, energy, clearance and support limits. Use the previous half-picosecond sampling result as a reference. Do not fit the timing to a trial on the gear.

## Separate timing from information

- **One update late.** Read at the same times, but apply each command a period later. The known initial speeds determine the 12 ps command. The last useful reading is at 60 ps.
- **Driver only.** Leave the timing unchanged and use zero for the follower speed fraction throughout. This single-sensor rule cuts the motor as the input approaches its target speed.
- **Clock only.** Use the [development recording](../reports/startup-signal.json) from Cut 33. Average each consecutive group of 24 commands. Apply these seven means in order. This preserves the impulse of the original recording. The need for a clock remains even if neither shaft is measured.

Also try intervals of **1, 2, 3, 6, 21, 28 and 42 ps** with both shaft readings and no delay. A change just before the teeth meet may matter more than one just after. Report every tested setting without inferring that all shorter intervals must work.

## Count failures and losses

Use Move 42, Free 92 and Ring 94 with their unloaded starting angles and the same opposing brake rated at 1,070 pN nm. For each of the 11 methods simulate 16 positions in each direction at 5 fs and 1.25 fs. Repeat all 2,112 launches in reverse traversal and method order. Check the complete records and hashes of the trajectories. Import Step and Live from the [earlier measurements](../reports/startup-feedback.json.gz) and leave the 96 other starts on each gear unchanged.

Keep the [work accounting](startup-feedback.md#repeat-the-startup-test) at 0.5 ps resolution. These extra observations check the motion and energy after the fact. The motor sees only the scheduled readings. Compare energy and output on shared successes. Report a torque floor only for complete coverage.

The drawings share the same contact surfaces and we already know the reference outcomes. This is a follow-up on the same rigid gears. Even the delayed controller assumes exact readings and an ideal actuator. No sensing energy or moving controller parts are included.

## Reproduce the test

Use a checkout with the [startup measurements](startup-feedback.md#repeat-the-startup-test) and [native libraries](../AGENTS.md#checks). Give the run a fresh directory on a volume with at least 12 GB to spare. Use one thread per numerical library.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=scripts/workshop/sparse_feedback.py
python "$p" control
python "$p" measure --root "$RUNS" --workers 4
python "$p" repeat --root "$RUNS" --workers 4
python "$p" verify --root "$RUNS"
python "$p" check
```

Use `record` before `verify` when creating both output files in a fresh checkout. Use `check` alone to audit the recorded outcomes without integrating. A repeat must agree with every file in the first run. The output excludes the known development start on Cut 33 used by `control`.

The [driver](../src/nanollm/workshop/sparse_feedback.py) requests a new motor gain from the native solver only at the stated interval. For delayed or single-shaft feedback it simulates just enough of the startup to obtain the next reading. It checks each resulting prefix against the complete motion. Reintegrating those prefixes costs extra computation. A step count in the report counts the steps in each complete recorded trajectory once.

The [audit](../src/atompile/sparse_feedback.py) checks every change of command against the allowed readings and verifies that the command stays exactly constant between updates. The [original scoring code](../src/atompile/startup_feedback.py) then checks the work, impulse, motion and final decision with those commands.

## Follow a command from speed to work

The AtomPile tables are in preparation. The examples below need the completed archive. The [reader](../src/atompile/startup_readings.py) keeps starting conditions, speed readings and results in separate tables. Start with the six updates to the motor on Move 42. For each update, print the time in ps, each shaft's speed as a fraction of target and the next command as a fraction of full torque.

```python
import os
from atompile import startup_readings as motor

db = motor.evidence("artifacts/experiments/startup-readings",
                    sha256=os.environ["MANIFEST"])
result, readings = next((r, t) for r, t in motor.paired(db)
                        if r["profile"] == "every12"
                        and r["drawing"] == "both-34-042")
for instruction in motor.decisions(readings):
    print(instruction)
print(result["ok"], result["failures"])
```

The driver and follower have opposite rotation targets. A ratio of +1 means motion at the intended speed **and** in the right direction. The read time is earlier than the command time in the delayed condition. A decision at 12 ps with that delay uses the known zero speeds at release. With the single sensor the follower field is empty. Fixed schedules yield no speed decisions.

```python
from math import fsum, isclose

windows = list(motor.intervals(readings))
spent = fsum(w["positive_eV"] for w in windows)
assert isclose(spent, result["input_eV"])
print(windows[24]["time_ps"], windows[24]["motor_pN_nm"])
print(result["brake_eV"], result["supply_eV"])
```

We record half-picosecond blocks even during a 12 ps hold so the work audit can detect an extra change of command. The final block starts at 84 ps and covers the rest of the drive. Count forward motion when computing positive motor work. Subtract backward motion for net work. If internal mechanical energy falls, the supply calculation also charges that contribution. Keep measured brake work separate. Travel after a command and the speed samples between updates would leak information to a controller.

To see the actual starting pose, recover the driver and follower from their local coordinates, rotate by the indexed start and the seated angle, then translate the follower to its shaft. The assembly lists the driver sites first.

```python
shapes = motor.library(db)
start = list(motor.starts(db))[result["start"]]
pair = motor.assembly(shapes, start)
print(pair.z.shape, pair.initial.shape, pair.bonds.shape)
print(motor.replay(db))
```

`replay` recomputes the grades of the 3,072 practice runs, including failures, and checks nine controls on Cut 33. Compare each protocol on the same physical starts at both steps. The 768 reference grades describe the original bank of 128 starts per drawing at each step. Of those 128, each motor experiment changes only the 32 starts from rest under torque.

### Run the same start from the atoms

Build the [native kernels](../AGENTS.md#checks). The following continuation needs the starting conditions and the command rule. The only recording the controller can use is the fixed Cut 33 calibration, which the speed-based policies ignore.

```python
from nanollm.workshop import reading_archive

signal = motor.recording(db)
fresh = reading_archive.simulate(shapes, start, result["profile"], signal)
print(fresh["trace"] == result["trace_sha256"])
```

The equality checks all 18 columns of every step. Differences in floating point arithmetic can change a digest. Compare the measured work, limits and final decision as well. The checks on the Spark cover the same host and build. Working with only a few related shapes limits what can be learned about new gears. Keep whole drawings together when making a split.
