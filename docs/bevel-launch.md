# Does the motor sense the teeth?

A motor on a rigid rotor reads the same angular speed at the shaft and the rim. The [controller game](bevel-control.md) relies on this. At the selected gain of 10, even a 10% speed error changes the requested torque by a full nominal load before clipping. A flexible shaft can carry waves and the teeth can move relative to the motor. What feedback would the motor actually receive?

Use the [locked programs](../reports/bevel-control-validation.json) in a short, fully atomistic launch. For each program use the same mounting and both signs of the same 810 pN nm nominal load. Test the first **9 ps** at a target of 36 ps per tooth. That is one quarter of a pitch, or 1/32 of a turn. Both shafts start at speed. There is no external command on their positions. We chose the comparison after qualifying the five finalists and before inspecting the held-out control results.

| Program | Input shift, Å | Output shift, Å | Gain | What changes |
| ---: | ---: | ---: | ---: | --- |
| 40 | 1.625 | 1.125 | 5 | Baseline |
| 41 | 1.625 | 1.125 | 10 | Feedback only |
| 58 | 1.750 | 1.000 | 5 | Mount only |
| 59 | 1.750 | 1.000 | 10 | Both, selected by the game |
| 14 | 1.500 | 1.125 | 10 | Choice from the mean ranking |

## Why the gain hardly mattered at launch

**The controller saturates.** Doubling the gain from 5 to 10 left 71 of the 72 unheated torque commands unchanged at 0.1 fs. This compares two mountings, two directions and 18 readings per run. For program 59, 33 of 36 commands hit one of the limits. In both directions the input shaft end and the tooth rim turned in opposite directions at five of the 18 readings. At 1 ps in the forward run, the end was reversing at 1.08 times the target speed while the rim still advanced at 1.16 times the target.

| Program | Forward speed gap | Reverse speed gap | Mean gap | Output travel / requested | Peak mesh force, nN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 1.6221 | 1.6170 | 1.6196 | 0.8228 | 1.158 |
| 41 | 1.6221 | 1.6170 | 1.6196 | 0.8228 | 1.158 |
| 58 | 1.6323 | 1.5977 | 1.6150 | 0.8112 | 1.173 |
| 59 | 1.6323 | 1.5977 | 1.6150 | 0.8112 | 1.173 |
| 14 | 1.6204 | 1.3172 | 1.4688 | 0.8817 | 0.866 |

These are the [0.1 fs launches](../reports/bevel-launch.csv). Gap is the absolute input end versus rim speed difference in units of the target speed. The last two columns average over the two directions. Program 14 had the smallest average gap and the most output travel, but the individual directions reached 105.45% and 70.88% of the requested angle. An average can hide a large directional asymmetry.

The one command difference came at the last reading, at 8.5 ps in reverse. Programs 58 and 59 requested 1.608 and 1.966 times the load. Averaged across directions, the higher gain drew an extra 0.0341 eV from the motor, with less than 10⁻¹² eV difference in load work over 9 ps. The rigid reference misses the distinction between rim and end entirely. It predicts 71.27% of the target output angle for program 59. The flexible assembly reached 81.12% at the output end and 88.73% at its rim.

**Check the start and the time step.** Repeating the unheated runs at 0.2 fs changed the primary speed gap by at most 0.000072. The two warm preparations changed the controller response much more. The gain comparisons then differed at 17 and 12 of the 72 readings, respectively. The largest absolute work residual in a heated drive was 0.131 eV, compared with 0.000028 eV for the unheated 0.1 fs drives. Treat warm comparisons as diagnostics pending the [coupled step check](#does-a-finer-bath-step-reduce-the-heating-error).

The [2,280,000 integration steps](../reports/bevel-launch.json) include the six heat preparations. In 1,510 saved frames no original neighbor was lost and no new intercomponent pair crossed the monitored threshold. The closest mesh separation was 0.736 times the reference pair diameter. These checks use sampled positions. They do not measure chemical bond breaking or rule out shorter events.

To verify the gain comparison from the [archived readings](../reports/bevel-launch-runs.json.gz), run this at the root of the checkout.

```python
import gzip
import json

with gzip.open("reports/bevel-launch-runs.json.gz") as f:
    records = json.load(f)["runs"]
for start in ("refined", "coarse", "warm-a", "warm-b"):
    changes = []
    for base in (40, 58):
        for sign in ("forward", "reverse"):
            low, high = (records[f"p{k}-{start}-{sign}"]["readings"]
                         for k in (base, base + 1))
            changes.extend((base, sign, a["time_ps"]) for a, b in zip(low, high, strict=True)
                           if a["command"] != b["command"])
    print(start, len(changes))
```

## How does torque reach the atoms?

The two ends each have a single angular coordinate. At each end, 435 atoms turn together about the corresponding installed axis. Every 0.5 ps the input reads **its own end rate** and applies a torque until the next reading. The torque in multiples of the signed nominal load is `clip(1.25 + gain × (1 − speed / target), 0, 2)`. The output end turns against a viscous load that reaches the nominal torque at target speed. Keep 56 original anchors on each nanotube fixed. All **9,110 remaining sites** move in three dimensions, including the other atoms in the bearings. LAMMPS evaluates every interaction using AIREBO.

The [integrator](../src/nanollm/bevel/launch.py) uses one half impulse of the current forces, one drift and one half impulse at the new positions. The moments on the two ends come from the forces on their constrained sites. Only those sites contribute to the corresponding end inertia. The other atoms carry their own kinetic energy. Integrate viscous decay analytically between two half drifts on the output. Evaluate both input impulses with the same command. Charge the motor for the torque times the actual angle traversed.

Account for the change in potential energy and the kinetic energy of **all** atoms, including the end groups. Store the work received by the load, net input work, positive input work, any heat from preparation and the energy residual separately. The launch can use a reserve of kinetic or elastic energy. Load work during a short segment is a diagnostic. It does not establish an efficiency rating.

## What do the speed measurements mean?

For each gear use the outer 10% of sites by initial CAD radius. Fit angular velocity about its installed axis by least squares with atomic masses as weights. Project each velocity onto the direction of motion under unit rotation. Divide the sum of axial angular momenta by the instantaneous moment of inertia of those same sites. This readout can include transverse motion of the rim.

- **Primary measurement** · At the 18 command readings from 0 through 8.5 ps, take the absolute difference between the input end and rim speeds. Average and divide by the target speed magnitude. Use the 0.1 fs trajectory. Report both directions separately and their mean. The reading at 9 ps would affect the following interval and stays out of the mean.
- **Controller sensitivity** · Recompute the command from the rim speed on each of those same states. This measures disagreement at a fixed state. Driving on rim feedback would create a different trajectory.
- **Motion** · Compare actual output angle with the requested signed angle. Record rim orientation relative to its own relaxed start, shaft motion, mesh force and work. Use the matching opening of a rigid simulation as a reference.
- **Numerical checks** · Repeat without heat at 0.2 fs. Check energy errors, constraints, initial velocities and terminal forces. Inspect changes to the set of near neighbors at every checkpoint. An intact frame cannot rule out an event between checkpoints.

There is one installation per mounting. Repeating it with two signs, two steps and two heat preparations does not measure a population success rate. The study leaves long-term torque transfer, wear and a full driven pitch unresolved.

## How are the starts prepared?

For each mounting, use the [same minimizer and marked anchors](bevel-flex.md#what-moves) at the CAD launch angle. The stopped end groups and tube anchors keep their positions. The first two runs in each direction start from this minimum. Two further starts use 1 ps of Langevin dynamics on the free sites with a target of 300 K and friction of 10/ps. Share the same random draws by original site across mountings. This preparation does not establish equilibrium or reproduce quantum statistics.

Keep the instantaneous velocities from heating and add the requested rotational velocity to each gear atom at its current location. Leave the tube velocities unchanged. Remove the heat bath for the entire drive. Both directions and all controllers at a given mounting share the same starting coordinates and underlying thermal velocities.

### Does a finer bath step reduce the heating error?

The [heating check](../configs/bevel-bath.json) follows a nonzero energy residual in the first 0.25 ps. During preparation only the heat bath supplies energy. Sum its net contributions to kinetic energy, then subtract the change in **total** energy of the particles. Compare the maximum absolute residual during 1 ps across 0.2, 0.1 and 0.05 fs steps. Keep the same two seeds in all three assemblies. With the shifted mounting also start program 59 in the forward direction and inspect the next motor decision at 0.5 ps.

Changing the number of random draws with the step size would change the heating history. Instead, take each original standard normal `z` and one independent normal `u`. For two half steps with velocity decay factor `c` per half step, use

```text
a = (c z + u) / sqrt(1 + c²)
b = (z − c u) / sqrt(1 + c²)
```

The two rows have unit length and zero dot product. For Gaussian inputs this gives two independent standard normals. When damping is the only process, the first kick decays by `c` before the second. Their combined standardized kick `(c a + b) / sqrt(1 + c²)` recovers `z`. Repeat the split for the finer pair. Interatomic forces act between kicks, so the positions and temperatures are still free to diverge.

The [driver](../scripts/bath_refine.py) replays the first quarter ps of the centered warm-a preparation at the original step, rejecting any difference in the samples or arrays. New measurements require the original LAMMPS build and launch checkpoints. The final audit verifies those records and the new checkpoints without another integration.

```sh
python scripts/bath_refine.py control
python scripts/bath_refine.py run
python scripts/bath_refine.py verify
```

### What changed when the step was halved twice?

**The energy residual fell on all six preparations at each refinement.** The [recorded histories](../reports/bevel-bath.json) combine two thermal seeds at each mounting. An exact repeat of the first 1,250 steps checked the original implementation. The finer steps then added 210,000 integration steps across the six heating runs and the two short launches at each new resolution. Both computers verified the saved records.

| Step | Median peak residual over 1 ps | Range across six starts | Final temperature range |
| --- | ---: | ---: | ---: |
| 0.20 fs | 0.31919 eV | 0.30456–0.32360 eV | 299.00–304.69 K |
| 0.10 fs | 0.07655 eV | 0.07471–0.08109 eV | 299.14–305.29 K |
| 0.05 fs | 0.02047 eV | 0.01861–0.02148 eV | 298.89–305.92 K |

After 1 ps, the free atoms in the 0.10 fs runs differed from those in the 0.05 fs runs by 0.0285–0.0446 Å root mean square. This distance exceeded the corresponding 0.20 fs difference on three of the six starts. Better energy balance alone gives little assurance that a particular warm trajectory is repeatable.

Now apply program 59 to the shifted mounting at 810 pN nm. The table shows the next control decision after half a picosecond of motion. End and rim speeds are multiples of the requested input speed. The command is a multiple of the load torque.

| Preparation | Step | End speed | Rim speed | Next command |
| --- | ---: | ---: | ---: | ---: |
| A | 0.20 fs | 1.840 | 1.399 | 0 |
| A | 0.10 fs | 2.477 | 1.020 | 0 |
| A | 0.05 fs | 2.492 | 1.198 | 0 |
| B | 0.20 fs | 1.029 | 0.890 | 0.960 |
| B | 0.10 fs | 0.430 | 0.754 | 2 |
| B | 0.05 fs | 0.542 | 0.538 | 2 |

For B the coarse step called for nearly the nominal torque. Both finer steps chose the maximum. For A every step chose zero, even as the measured speeds changed. Heating and motion were refined together, so this test cannot attribute the change to one of those stages alone. Each preparation has just one measured decision after release.

## Recreate the trajectories

Use the [LAMMPS build instructions](bevel-flex.md#reproduce-the-comparison) in a checkout with the registered control decisions. Run each line in order. To use several cores, launch concurrent copies of the same stage and wait for all of them before continuing. Each process loads one serial shared library. Keep the same numerical build and source files for a study.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pytest -q tests/test_bevel_launch.py
python scripts/bevel_launch.py plan
python scripts/bevel_launch.py relax
python scripts/bevel_launch.py heat
python scripts/bevel_launch.py run
```

The [measurement script](../scripts/bevel_launch.py) creates three relaxed assemblies, six heated preparations and 40 driven trajectories. The [plan](../configs/bevel-launch.json) calls for **2,280,000** force steps, about 95 CPU hours at 0.15 seconds per step. Every 0.25 ps a checkpoint keeps coordinates, velocities and forces in CAD order. Each block includes the measurements at every step, a checksum and the hash of its predecessor. At the next block the code opens a fresh neighbor list, checks the initial energy and forces and continues using the saved forces. A restart follows the same sequence of arithmetic as an uninterrupted run.

For a limited check, use a separate root with `--root runs/launch-check` on each command. Pass `--name center` to `relax`, then `--name p40-coarse-forward --blocks 1` to `run`. This skips heating and stops at 0.25 ps. Repeating the second command advances one more block.

## Check the energy and speed records

The [audit](../scripts/launch_audit.py) traverses the checkpoint chain, rebuilds the positions and velocities of both ends with a second rotation implementation and checks the kinetic energy against the Cartesian velocities. It reconstructs the torque held through each integration step, angular impulses, viscous damping, both works and residuals. It also recomputes forces between components from neighbor pairs at each checkpoint and records every threshold crossing.

```sh
python scripts/launch_audit.py
python scripts/launch_audit.py --verify --recompute reports/bevel-launch-replay.json
python scripts/launch_results.py
python scripts/launch_results.py --verify
```

The optional `--recompute` opens a new serial LAMMPS instance for each of the six starting and minimized structures and 1,510 time checkpoints. It checks every force component and total potential energy. To audit on another numerical build, use a new replay report. A successful replay checks the saved states. It does not imply that roundoff would allow trajectories to remain identical under continued integration.

On the [second build](../reports/bevel-launch-replay.json), all 1,516 AIREBO evaluations agreed to within **4.81 × 10⁻¹⁰ eV/Å** per force component and **5.39 × 10⁻¹⁰ eV** in potential energy. This checks the numerical implementation of a single force law. See the [comparison of force laws](bevel-forces.md) for a separate check on physical assumptions.

The [summary script](../scripts/launch_results.py) keeps one row per direction, preparation and program. It adds a rigid comparison with the same mounting, load, end torque rule and launch duration at a 2.5 fs step. In the rigid model the end and rim rates coincide by construction. The reported command gap is the average absolute difference in multiples of the nominal load. The force columns include the maximum instantaneous magnitude and the largest trapezoidal mean magnitude over 0.1 ps. The terminal sample does not enter the list of controller readings.

## Follow one shaft through the frames

The [reader](../src/nanollm/bevel/launch_data.py) keeps each force vector next to its atom, including atoms held by the bearings. For a prepared copy of [Bevel Launch](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-launch), inspect program 59 and its timing this way. All tables belong to a single training split because the starts and geometry are shared. Keep whole runs and their related preparations together when selecting examples.

```python
import json
from pathlib import Path
import numpy as np
from atompile.snapshot import Snapshot
from nanollm.bevel import launch_data

pin = json.loads(Path("reports/bevel-launch-dataset.json").read_bytes())["sha256"]
db = Snapshot("artifacts/experiments/bevel-launch", sha256=pin)
name = "p59-refined-forward"
metadata = launch_data.find(db, name)
print(metadata["samples"], metadata["frames"])
trace = launch_data.read_trace(db, name)
for frame in launch_data.read_frames(db, name):
    np.testing.assert_equal(frame.energy_ev, trace["potential_ev"][frame.step])
    print(frame.time_ps, trace["drive_rad_ps"][frame.step],
          trace["drive_rim_rad_ps"][frame.step], frame.forces.sum(axis=0))
```

The [builder](../scripts/launch_package.py) needs the local checkpoints and the numerical replay above. The [data audit](../scripts/check_launch.py) needs only the published package, code and reports. It checks all sites, bonds, frames and step records, reconstructs the paired comparisons and reruns the rigid reference. Use a fresh target directory for the build.

```sh
python scripts/launch_package.py
DRIVE_DIR=artifacts/experiments/bevel-launch
DRIVE_SHA=$(python -c 'import json; print(json.load(open("reports/bevel-launch-dataset.json"))["sha256"])')
python scripts/check_launch.py "$DRIVE_DIR" --sha256 "$DRIVE_SHA" --out reports/bevel-launch-audit.json
```

### When does the shaft end turn backward?

Open the [launch replay](../examples/bevel/shaft.html) from a local copy of the repository. Step between motor readings to see when the shaft end and rim disagree. The 37 position frames are from the [data release](../reports/bevel-launch-dataset.json).

At **1.00 ps** in the forward, unheated 0.1 fs launch of program 59, the motor end was turning at **−1.084** times its target speed. The outer tooth sites were moving at **+1.162**. The controller responded to the end reading with its maximum torque of 1,620 pN nm. A half picosecond later it cut the torque to zero. In the reverse run at the same instant, the two readings were −1.106 and +1.333 relative to the reversed target. The signs differed at **5 of the 18 decisions** in each direction. The velocity of the end group can give the wrong direction for the teeth.

The [trajectory exporter](../scripts/shaft_view.py) reads either a Bevel Launch or a Bevel Pitch snapshot without the original run folders. Pass the corresponding manifest digest. Choose a drive run from the `runs` table. It checks the command history against the specified feedback law and refuses to replace an existing file.

```sh
LAUNCH_SHA=$(python -c 'import json; print(json.load(open("reports/bevel-launch-dataset.json"))["sha256"])')
python scripts/shaft_view.py artifacts/experiments/bevel-launch --sha256 "$LAUNCH_SHA" \
    --run p59-refined-forward --out runs/shaft.html
python scripts/shaft_view.py artifacts/experiments/bevel-pitch --sha256 "$PITCH_SHA" \
    --run p59-refined-reverse-average --out runs/reverse.html
```

Switch between the input and output. The chart uses the signed target for both shafts and shows the applied input torque below. Each visible atomic frame is a measured snapshot 0.25 ps apart, with each position rounded to 0.01 Å. Speed samples are 0.005 ps apart. At the command times the rates come directly from the integration, before the next impulse. The terminal frame has no command. Use a browser with gzip stream decoding. The replay runs offline.

## Can an average speed reading help?

In the first 9 ps, program 59 applied either zero torque or the maximum torque at **17 of 18** forward updates and **16 of 18** reverse updates. At those instants, the average absolute difference between drive end and rim speed was 1.63 and 1.60 times the target speed respectively. These readings come from the finer unheated launches. The coarser calculation gave the same saturation counts. We examined these openings before deciding on a longer comparison.

The [follow-up](../configs/bevel-pitch.json) keeps the same motor, gain, mounting, input limit and 810 pN nm nominal load. The controller still receives one number every 0.5 ps. Change what it measures.

| Policy | Information at time $t$ | First command |
| --- | --- | --- |
| Instant | Current angular speed of the input end | Target speed assumed at start |
| Average | Change in the input end angle since $t - 0.5$ ps, divided by 0.5 ps | Same |

Neither policy gets to read the output or the teeth. Use the original 9 ps of unheated motion for the instantaneous controller, then [continue it](../scripts/bevel_pitch.py) without a reset to 36 ps. Restart the averaging controller from the identical initial positions, velocities and forces. The saved simulation must match every reading and atomic state in the first 0.5 ps except for the new command at its endpoint. That command affects the next interval. Repeating in both directions at both 0.1 and 0.2 fs requires 1,890,000 additional full-assembly force steps. The duration is the **target time** for one tooth to pass, irrespective of how far the output actually travels.

For each interval, measure the output angle change divided by the requested signed angular travel. The primary error is its absolute difference from one, averaged over all 72 intervals. Compare the errors for averaging minus instantaneous control. Report each sign and their mean at 0.1 fs. A negative change favors averaging. The 0.2 fs comparison checks numerical sensitivity. Also report the first 18 intervals and the remaining 54, clipping, motion of the rim, mesh forces and work. An output that overshoots can dissipate extra energy in the viscous load while doing worse at following the requested speed.

### What happened after 36 ps?

[Step through the forward run](../examples/bevel/pitch.html) with averaging. Switch to the output to watch how much less it oscillates. The drive end and the rim turn in opposite directions at **42 of 72** command times. The controller only sees the previous interval’s travel.

| Step | Direction | Instant error | Average error | Change | Output travel in teeth, instant → average |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.1 fs | Forward | 0.23016 | 0.19409 | −0.03607 | 0.905 → 0.932 |
| 0.1 fs | Reverse | 0.27379 | 0.35339 | +0.07961 | 0.809 → 0.707 |
| 0.2 fs | Forward | 0.23040 | 0.19400 | −0.03639 | 0.904 → 0.933 |
| 0.2 fs | Reverse | 0.33525 | 0.35470 | +0.01946 | 0.749 → 0.705 |

The primary average [change in tracking error](../reports/bevel-pitch.json) was **+0.02177** at 0.1 fs. Forward, the gain from averaging came entirely after 9 ps. In reverse, tracking got worse during both parts. The forward result repeated at 0.2 fs, but in reverse the instantaneous controller lost much of its lead. The combined change at 0.2 fs was **−0.00847**. Comparing the controllers using only that timestep would reverse the ranking. A [follow-up with recorded commands](bevel-open-loop.md#what-happened-when-we-exchanged-commands) separated the effect of the torque sequence from changes in the mechanical state and step.

Averaging also came at a cost. For the two 0.1 fs histories combined, the positive work supplied rose from **9.29 to 48.74 eV**. Work delivered to the brake fell from 6.55 to 6.06 eV. The [command histories](../reports/bevel-pitch-controls.json) show that both controllers often saturated. Instantaneous feedback requested zero or maximum torque on 137 of 144 intervals, averaging on 141. Switching the reading on the same recorded state would sometimes send the torque all the way to the opposite limit. That calculation only describes the next command. A different torque changes future readings.

No saved snapshot triggered the contact warning. A [second LAMMPS build](../reports/bevel-pitch-replay.json) evaluated all 1,160 saved frames. The largest absolute difference was 2.84 × 10⁻¹⁰ eV in potential energy and 2.04 × 10⁻¹⁰ eV/Å in a force component. Agreement on saved positions still leaves sensitivity to timestep over long histories. The [next test](bevel-open-loop.md) keeps the torque constant or exchanges two recorded sequences to isolate the effect of the commands.

### Continue a measured launch

The [runner](../scripts/bevel_pitch.py) needs the original unheated 59 trajectories and the shifted relaxation on their original host. It keeps the same integrator and impulse timing. The [analysis](../scripts/pitch_results.py) reconstructs the estimated speed and impulse for every step. It repeats the energy and constraint checks, including all atomic coordinates every 0.25 ps. Optional replay evaluates each saved state again with a separate LAMMPS build.

```sh
python scripts/bevel_pitch.py --list
python scripts/bevel_pitch.py --name p59-coarse-forward-average --limit 2
python scripts/bevel_pitch.py
python scripts/pitch_results.py
python scripts/pitch_results.py --verify --recompute reports/bevel-pitch-replay.json
python scripts/pitch_results.py --read
```

Run one process per trajectory or start several copies without `--name`. Each one claims the next available trajectory. The two launch folders stay separate. Supply both when rechecking atomic positions and forces. The final command only reviews the summary and the compressed records.

### Reconstruct a motor command from the public tables

The [pitch export](../scripts/pitch_package.py) joins a continuation to its original 9 ps without duplicating the boundary. Each row of `intervals` pairs a reading and chosen torque with the outcome of the **following** 0.5 ps. In particular, `average` looks back and `drive` looks ahead. Predict a command from the former. Using the latter would leak future information.

```sh
python scripts/pitch_package.py build
python scripts/pitch_package.py audit --sha256 "$PITCH_SHA"
python scripts/pitch_package.py audit --sha256 "$PITCH_SHA" --verify
```

Use the printed digest for `PITCH_SHA`. Building needs the two trajectory folders and the independent LAMMPS force report. The audit uses the dataset and the small records in this repository. It reconstructs every restart, checks the common initial motion through the first feedback decision and replays the torque, work and speed calculations. It also checks that the four instantaneous continuations preserved every earlier step.

The same [frame reader](../src/nanollm/bevel/launch_data.py) works for both exports. The calculation below takes angular differences on the input shaft and checks the normalized commands directly from scalar samples. It excludes the final command, which never drives a step.

```python
import os
from pathlib import Path
import numpy as np
from atompile.snapshot import Snapshot
from nanollm.bevel import dynamics, launch_data

db = Snapshot(Path("artifacts/experiments/bevel-pitch"), sha256=os.environ["PITCH_SHA"])
key = "p59-refined-reverse-average"
run = launch_data.find(db, key)
trace = launch_data.read_trace(db, key)
step = 2 * run["steps_per_block"]
speed = -dynamics.PITCH / run["pitch_ps"]
angle = trace["drive_rad"][::step]
observed = np.r_[1., np.diff(angle[:-1]) / (run["interval_ps"] * speed)]
planned = np.clip(run["bias"] + run["gain"] * (1 - observed), 0, run["limit"])
actual = trace["command_ev"][:-1:step] * dynamics.TORQUE / run["load_pn_nm"]
np.testing.assert_allclose(actual, planned, rtol=0, atol=1e-8)
```

### Read decisions without atomic frames

The [`runs` and `intervals` tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-pitch) with their source credits, license and manifests take 760,523 bytes. These suffice to reproduce the [tracking error and controller decisions](../reports/bevel-pitch-controls.json) without the 3D movie or a simulator. The [reader](../src/atompile/pitch.py) separates the observations at each update, the chosen torque and the results of the following half picosecond. It independently checks that the mean speed available at decision $i$ equals input travel relative to target in interval $i-1$. The initial mean is one. Neither the measured torque nor any output data are part of the observation.

```sh
PITCH_SHA=$(python -c 'import json; print(json.load(open("reports/bevel-pitch-dataset.json"))["sha256"])')
python scripts/download_tables.py bevel-pitch --table runs train --table intervals train --out artifacts/tables --limit-mb 2
python scripts/pitch_controls.py --folder artifacts/tables/bevel-pitch --sha256 "$PITCH_SHA" --verify
```

```python
from atompile.pitch import trajectories
from atompile.snapshot import Snapshot

db = Snapshot("artifacts/tables/bevel-pitch")
for run in trajectories(db):
    step = run.decisions[1]
    print(run.name, step.reading.time_ps, step.command)
    print(run.command(step.reading, sensor="instant"),
          run.command(step.reading, sensor="average"))
    print(step.outcome.output)
```

The middle line asks which torque each sensor would command with **the same recorded history**. Only the recorded command led to the observed outcome. Compare the two independently integrated trajectories to see what happened after changing the controller. A controller trained to predict torque should get just the chosen sensor, with the control settings held fixed. Group entire runs when splitting examples and account for the shared starts.

## What if a second model takes over during the reversal?

At 1 ps the end of the input shaft is moving backward relative to its target while the rim is moving forward. The motor has just chosen its maximum torque. How much of its next motion depends on the force law?

The [restart plan](../configs/bevel-restart.json) uses the two unheated 0.1 fs trajectories of program 59, one for each sign of the load. Start at the observed positions, velocities, angles and rates at 1 ps. Keep the motor torque fixed until the end of the test and keep the same viscous load. Zero the work counters and use the new initial energy under each potential. There is no intermediate relaxation.

- In one branch continue with AIREBO. In the other, evaluate all four [AIMNet2 members](bevel-forces.md#what-is-fixed) on **every new pose**. Average the four energies and four Cartesian fields. The same assembly advances under that mean force. Member disagreement along this path cannot measure differences between four independently driven assemblies.
- For each branch take either 100 steps of 0.1 fs or 200 of 0.05 fs. Use the same [constrained shaft integrator](../src/nanollm/bevel/launch.py) and the same initial state for both resolutions. Compare the coarse AIREBO trace with the original 101 samples, including the starting one.
- At 1.010 ps subtract the AIREBO input end rate from the neural result and divide by signed target speed. Report this separately for both directions at 0.05 fs. Check the change with timestep, the direction of the rim, the energy residual, site motion and the distance graph.

This deliberately probes an abrupt change of model at an unusual moment. Both initial conditions came from AIREBO. The assembly exceeds the [size range validated by the AIMNet2 authors](https://github.com/isayevlab/aimnetcentral/blob/main/docs/models/aimnet2.md#limitations) by a large factor. Only 2% of a feedback interval elapses. A short continuation can show sensitivity to the initial forces. It cannot establish whether either model predicts the next motor command correctly.

### What happened after the switch?

**The shaft end and rim continued turning in opposite directions at all 1,208 samples.** Changing the force law changed the predicted speed. The neural trajectories developed large energy errors and extreme individual forces, so keep them as diagnostics. The [comparison](../reports/bevel-restart.json) includes both timesteps for each model and sign. The [work audit](../reports/bevel-restart-work.json) accounts for every step.

| Direction | End rate, AIREBO | End rate, neural mean | Difference | Output rate, AIREBO | Output rate, neural mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward | −0.95768 | −0.88980 | +0.06788 | 1.00286 | 0.93266 |
| Reverse | −1.02608 | −0.96899 | +0.05709 | 0.61505 | 0.55246 |

Rates are measured 10 fs after the switch with a 0.05 fs step and divided by the corresponding signed targets. The end is the driven end of the input shaft. The coarser 0.1 fs step gave differences of +0.06674 and +0.05684. Despite the close ratios, the largest site separation between the two models at the finer step reached 1.04 Å forward and 1.09 Å in reverse at the end of the interval.

| Neural restart | Step, fs | Final energy residual, eV | Largest absolute residual, eV | Largest site charge by magnitude, e | Largest site force, eV/Å |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward | 0.10 | −16.600 | 17.830 | +22.075 | 5,409 |
| Forward | 0.05 | −23.022 | 23.946 | +21.217 | 5,483 |
| Reverse | 0.10 | −7.627 | 31.042 | +21.141 | 5,396 |
| Reverse | 0.05 | +1.755 | 3.731 | +21.477 | 5,587 |

The first two energy columns refer to motion under the four-model mean. Every peak in the last two columns came from member 2. Its largest charge always occurred on carbon 8811, despite every member's total charge remaining within 0.000004 e of zero. The other three members' absolute site charges stayed below 0.93 e. Distances on 19 to 21 original edges exceeded their cutoffs at the worst frames on the neural trajectories. The distance checks alone do not establish that bonds broke.

Even the smallest absolute final residual in the table was over 4,400 times the work at the load in that run (0.000395 eV). The four AIREBO controls stayed within 1.05 × 10⁻⁸ eV throughout and retained every original edge by the same distance criterion. These observations apply to an abrupt switch from two unusual states. They give no estimate of physical accuracy for either model.

### How much of the energy error comes from the forces?

The forward neural restart at 0.1 fs developed a **17.83 eV** peak discrepancy in the work balance. The final discrepancy was −16.60 eV, while the load received only 0.00109 eV. AIREBO's peak discrepancy from the same start at the same resolution was 0.0000000061 eV after rounding up. We designed this [diagnostic](../configs/bevel-work.json) after observing the end of this particular neural continuation. Keep all four members and the original comparison.

Let $\Delta x$ be the change in all Cartesian positions in one step. Estimate the work done by the force field using both ends, $W_F=(F_0+F_1)\cdot\Delta x/2$. With $W$ the external input less the load, the change in the recorded residual is

$$
W-\Delta K-\Delta U =
\underbrace{-\Delta U-W_F}_{\text{potential and force work}}+
\underbrace{W+W_F-\Delta K}_{\text{kinetic energy and work}}.
$$

The [calculation](../src/nanollm/bevel/work.py) evaluates the first term for each member at the **same positions**. For the second term, only the mean forces advanced the machine. On a free atom of mass $m$ the two half kicks and intervening drift give a contribution $h^2(\lVert F_0\rVert^2-\lVert F_1\rVert^2)/(8m)$, where $h$ is the time step. We check this per atom. The constrained shaft ends are treated separately.

At steps 1, 50, 94 and 100, evaluate the four networks at 15 additional positions evenly spaced along the straight line between endpoints. These include the step that ended at the largest cumulative error and the last step. Compare one, two, four, eight and sixteen trapezoids on each displacement and report the corresponding Simpson estimates when possible. This tests how well a few force samples capture the energy change along the line. It cannot correct the trajectory or establish that this energy function describes a moving gear.

```sh
.validator/bin/python scripts/bevel_work.py run
python scripts/bevel_work.py audit
python scripts/bevel_work.py replay --sha256 "$RESTART_SHA"
```

The first command requires the original completed 0.1 fs forward neural branch. The second checks the saved intermediate fields against the coordinates and recomputes both terms. The last uses the public restart data and [the analysis code](../scripts/bevel_work.py). It checks the endpoint fields and every displacement and integrates the recorded interior projections. It does not require the intermediate 10,092-site arrays.

### Why the final error reached 16.60 eV

Across the 100 steps the kinetic term sums to **−22.6268 eV**. The discrepancy between potential energy and the two endpoint forces contributes **+6.0265 eV**. These partly cancel. The free atoms alone account for −22.6268 eV through the kick formula above, with less than 0.00000011 eV from the constrained atoms. The largest discrepancy in that per-atom identity was $2.54 \times 10^{-12}$ eV after rounding up. [Both terms and all force samples](../reports/bevel-work.json) are available for replay.

The table gives the potential term averaged over four models, in eV. More force samples can improve that integral along a recorded displacement. They leave the update to kinetic energy unchanged.

| Step ending at | One trapezoid | Four | Eight | Sixteen | Simpson, sixteen intervals |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | +0.000940 | +0.000939 | +0.000939 | +0.000939 | +0.000939 |
| 50 | −0.09563 | −0.00584 | −0.00310 | −0.00242 | −0.00220 |
| 94 | +10.83625 | +0.00987 | +0.12533 | +0.04220 | +0.01449 |
| 100 | −13.30786 | +0.33149 | −1.78006 | −1.12498 | −0.90662 |

On step 100 alone, member 2 produced an endpoint discrepancy of **−52.97 eV**. None of the other three exceeded 0.181 eV in magnitude on any step. Across the 17 positions on that last line, member 2 reached an absolute site charge of 22.13 e and a force magnitude of 5,196 eV/Å. The corresponding maxima across the other three were 0.93 e and 72 eV/Å. These are individual predictions on the same coordinates. They are reasons to distrust this restart as a test of the machine.

The apparent agreement at four intervals on step 94 also disappeared at eight. The last two rows give no evidence of a stable estimate near the scale of the work at the load. We cannot attribute the remaining discrepancy to a particular force defect from these samples, or infer how the other three models would behave if they advanced the gears separately.

### Can a neutral assembly still have extreme site charges?

The force models predict a signed partial charge on each atom. The net charge can be small when several large positive and negative predictions cancel. In the original [rate comparison](../scripts/restart_results.py), `max_abs_charge_e` is the largest absolute **sum** of the charges of a single model on one frame. To check individual predictions, the [work audit](../scripts/restart_work.py) records the site with the largest absolute charge in each model over each run. It also identifies the largest force magnitude and the largest single-step difference between the change in potential energy and the endpoint estimate of force work. Atom and ensemble indices start at zero. Step 0 is the restart frame. A step number for a work increment refers to its end.

We added this check after inspecting the coarse restart and seeing that the forward 0.05 fs energy discrepancy was larger than at 0.1 fs. It uses **all** the recorded steps at both resolutions. Unlike the extra evaluations on four [straight lines](#how-much-of-the-energy-error-comes-from-the-forces), it requires no further model calls.

```sh
python scripts/restart_work.py
python scripts/restart_work.py --verify
python scripts/restart_work.py --verify --sha256 "$RESTART_SHA"
```

The first two commands read the completed local restart runs. The third reads only the downloaded Bevel Restart tables and the checked-in reports. All three compare a hash of every position, velocity, angle, rate, scalar reading and individual model prediction with the original analysis. The decomposition uses the same [kinetic and potential terms](../src/nanollm/bevel/work.py) as the forward experiment.

### Repeat the switch

Use Bevel Launch in the standard download folder and its manifest digest as `LAUNCH_SHA`. The [runner](../scripts/restart_gear.py) prepares two small input files. Run the neural branch in the [separate CPU environment](bevel-forces.md#reproduce-the-force-measurements) after completing the arithmetic checks on the cold reference. Pass the resulting file as `CHECK`. Keep one thread per process. The two environments can share the same run directory.

```sh
python scripts/restart_gear.py prepare --sha256 "$LAUNCH_SHA"
python scripts/restart_gear.py run --model airebo
.validator/bin/python scripts/restart_gear.py run --model ensemble --check "$CHECK"
python scripts/restart_gear.py inputs --sha256 "$LAUNCH_SHA"
python scripts/restart_gear.py verify
```

The last two commands recover the source states and check the entire integration from the stored predictions. This includes both force impulses, the drift, the work ledger, the shaft constraints and reconstructed velocities at every step. The replay makes no calls to either force calculator.

### How to read the alternative forces

The [motion table](../cards/bevel-restart.md) distinguishes the force used to move the machine from the individual predictions on those positions. The `ensemble` runs use all four predictions at each step. The name ending `50as` means a 50 attosecond step, or 0.05 fs.

```python
from pathlib import Path
import numpy as np
import os
from atompile.ase import iter_bevel_motion
from atompile.snapshot import Snapshot

db = Snapshot(Path("artifacts/experiments/bevel-restart"),
              sha256=os.environ["RESTART_SHA"])
name = "p59-refined-forward-ensemble-50as"
step = next(iter_bevel_motion(db, name))
members = [next(iter_bevel_motion(db, name, member=i)) for i in range(4)]
mean = np.mean([x.get_forces() for x in members], axis=0)
np.testing.assert_array_equal(step.get_forces(), mean)
print(step.info["force_model"], step.arrays["motor"].sum(),
      max(abs(x.get_charges().sum()) for x in members))
```

Each member gets the same positions and velocities. Its energy, partial charges and forces refer to that member alone. Read the [ASE guide](data.md#read-the-right-angle-gears-with-ase) for velocity units and conventions at the fixed sites.

After verifying the continuations, build the comparison and archive from the same checkout. Set `RESTART_SHA` to the digest printed by the build. On a second host, the last command only needs the tables and the matching checkout with the published analysis.

```sh
python scripts/restart_results.py
python scripts/restart_results.py --verify
python scripts/restart_work.py
python scripts/restart_work.py --verify
python scripts/restart_package.py build
python scripts/restart_package.py audit --sha256 "$RESTART_SHA"
python scripts/restart_package.py audit --sha256 "$RESTART_SHA" --verify
```

The [replay](../scripts/restart_package.py) reconstructs all eight trajectories, verifies the averaged forces against the individual predictions and checks the paired differences at the two timesteps. It checks the [site and work report](#can-a-neutral-assembly-still-have-extreme-site-charges) from the release as well. A change in a measurement or in a run’s usage label prevents verification. No model call is needed.
