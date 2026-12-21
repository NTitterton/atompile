# Will the model transfer to a 4:1 reduction?

The [large-gear result](motion.md#three-turns-without-a-reset) was a simulator search on a 16-tooth driver and a 32-tooth output. The learned assembly policies have trained only on 8- and 16-tooth rotors in ratios 1:1 and 2:1. Here we give those policies an 8-tooth driver and a 32-tooth output. The [protocol](../configs/four-to-one.json) fixes the whole comparison before any measurement on that combination.

The parts are known. The 32-tooth wheel has appeared in placement tests and separate simulation studies. The specific **pair**, its 4:1 reduction, the output family for the assembly adapters, the pitch times and the restricted menu are new. This test of extrapolation cannot isolate which change matters. Its 64 installations represent one gear pair.

## What the designer can change

Keep the shafts in place. Use 16 combinations of four tooth edits on each rotor. The smaller gear can remain intact, lose its four end rows, lose those and two flank rows, or lose all ten rows around each tip. On the thicker wheel permit uncut teeth, both upper rows removed, both lower rows removed or all four recurring end rows removed. Cap broken carbon bonds with hydrogen according to the [fixed edit rules](synthesis.md#what-can-change). The fixed engineering comparison transfers the two fullest cuts from S16–S32. Include the unmodified pair as a separate comparison.

Translate the S16–S32 placement range by the difference in the largest radii of the two possible drivers, about 20.34 Å. Test four spans from 119.75 to 121.25 Å and two axial offsets of ±3.5 Å. Combine them with both signs of 1,080 and 1,620 pN nm at pitch times of 100 and 150 ps. For each installation give the model one two-pitch, fixed-speed measurement of the intact pair. Use the original five code groups with three singleton choices fixing the mount. The text also states the restrictions.

## Prospective comparison

Record the recommended assembly, whole-program and motor policies without additional tuning. Each policy independently ranks the 16 combinations from the same observation. Seal the choices before integrating any full cycle. Reuse the same motion for all policies that choose it. The final score cannot affect selection.

Use a constant input torque, viscous load and 100 N/m translating support, with both shaft speeds free. At nominal speed the allotted time covers one output turn. A pass must satisfy the [combined mechanical tests](radial.md#release-both-constraints). Speed, support, clearance and energy are checked even if the output extracted work. Repeat every edit under nominal operation, misalignment, overload, and a reverse start from rest. Match the disturbances on each installation. Repeat two of the eight installations in every load and pitch cell at 10 fs, half the original step.

The primary comparison is the motor policy against uniform selection among the 16 edits. Average the fraction of useful work relative to the ideal one-turn load work, capped at one with failures at zero. The shuffled comparison uses the motor policy's overall edit frequencies on every installation. Its purpose is to separate matching the request from almost always choosing a strong cut. The two hindsight controls may look at measured work. They bound what one common edit and what a different edit per window could accomplish.

Use 8,192 matched resamples of installation within signed load and pitch time for 95% intervals. This is uncertainty across the design grid under the specified disturbances. No hardware performance or transfer to unrelated machine families is implied.

## What the models chose before the test

All 64 prompts were distinct. None of the three adapters varied its first choice by installation. For each of the [192 decisions](../reports/four-to-one-forecast.json), an independent check of the maximum log probability in each tooth field recovered the sealed program. The mount fields have only one legal value.

| Selected adapter | First choice in every window | Index | Smallest driver share | Smallest follower share |
| --- | --- | ---: | ---: | ---: |
| Assembly, supervised epoch 5 | `000 100 204 303 400` | 0 | 96.72% | 63.88% |
| Library, self-play epoch 7 | `059 150 204 303 400` | 9 | 57.67% | 87.81% |
| Motor, self-play epoch 5 | `059 150 204 303 400` | 9 | 76.56% | 89.65% |

The two shares are the minimum probabilities assigned to the chosen edit over all installations **after normalizing within the four legal codes for each rotor**. The underlying scores varied across requests. In the motor model the median full-vocabulary mass of all four codes together was only 0.88% for the driver and 6.83% for the follower. These probabilities describe a ranking under constraints. They give no probability that a machine will work.

The assembly result must therefore equal the intact control. The two later policies and the shuffled motor control must also give identical results to each other. The comparison with uniform can measure the merit of one transferred edit. It cannot demonstrate adaptation to load, speed or alignment.

## Where did the output stop?

[Compare the 16 edits and 64 installations](../examples/large/reducer.html) · [Rebuild the comparison](data.md#test-transfer-to-a-larger-output-gear)

**No program passed.** The [4,096 primary trials](../reports/four-to-one.json) included 4,030 completed runs, 54 slips and 12 unseated starts. All 4,084 seated trials missed the second-half speed requirement. The 1,024 repeats at 10 fs also gave zero passes. Across both resolutions the simulator took 1,153,059,435 integration steps.

Every policy scored zero, including the hindsight choice for each installation. The motor advantage over uniform choice was zero in all 8,192 bootstrap samples. The result tells us that this entire menu failed under these conditions. **It cannot rank the policies.** The continuous measurements below were examined after seeing that result. They do not change the reward.

| Design | Atoms | Reached time limit / 256 | Mean travel | Mean load work | Peak force over limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact, assembly choice | 68,404 | 253 | 5.65% | 2.91 eV | 59 |
| Library and motor choice | 67,684 | 256 | 10.21% | 5.05 eV | 107 |
| Full cuts on both gears | 67,172 | 239 | 21.85% | 10.41 eV | 203 |

Travel is the signed output rotation in the requested direction as a fraction of one turn. Measure it and the work done on the load through the last simulated step, with both set to zero when the pair cannot seat. These values include failed machines. The two full cuts gave the most travel on average and overloaded the support on 203 of 256 tests. None of those 256 trials cleared every limit other than speed.

Among the 4,030 full-duration trials, 3,520 moved at less than 1% of target speed in magnitude over the second half. The most travel was **0.6996 turns** on the reverse start at installation 14 with both full cuts. It also missed support, clearance and tracking limits. Even among the 198 trials that met all the non-speed requirements, the best reached only 0.4834 turns. The minimum acceptable travel is 0.8 turns and second-half speed must reach at least 90% of target.

Here is how to reproduce the travel and work columns from a checked snapshot. The sign of the actual load includes the reversal. A measurement at 10 fs is a step-size check on the same installation.

```python
import math
from collections import defaultdict
from statistics import mean
from atompile.snapshot import Snapshot

pile = Snapshot("artifacts/snapshots/v1/atompile")
groups = defaultdict(list)
for batch in pile.batches("reducer_motion", "test"):
    for r in batch.to_pylist():
        if r["refined"]:
            continue
        direction = -math.copysign(1, r["load_pn_nm"])
        turns = direction * (r["follower_turns"] or 0)
        groups[r["candidate"]].append((turns, r["load_work_ev"] or 0))
for candidate, trials in sorted(groups.items()):
    turns, work = zip(*trials)
    print(candidate, len(trials), f"{mean(turns):.2%}", f"{mean(work):.2f} eV")
```

## Reproduce the benchmark

Run `observations` and the CPU test on the same machine with the same native build. The [model session](../src/nanollm/session.py) runs on the Spark and loads the backbone once. Only the first three commands precede the evaluation. The first command sees intact rotors alone. The recording command saves scores for all 192 decisions and seals all three policies together. To change hosts, copy `runs/four-to-one/observations.json` to the model host before prediction, then return its `predictions/` and `sealed.json` to the CPU host.

```sh
python scripts/reducer.py observations --workers 4
python scripts/reducer.py predict
python scripts/reducer.py sealed
python scripts/reducer.py test --workers 6
python scripts/reducer.py verify
python scripts/reducer.py report
python scripts/reducer.py check
```

Use the original adapter exports. For the packaged models, supply `--models artifacts/snapshots/v1 --motor-path artifacts/snapshots/v1/nanollm-motor` to `predict`. Every saved block contains the four conditions for one candidate and references the predictions' joint hash. Restarting `test` validates and skips saved trials. The final check recomputes all work and decision summaries from the recorded motions and verifies the four exported Parquet tables. It can run without CUDA or the CAD source.

## Test a new policy

The benchmark only has a test split. Expect the supplied game to return a tie for any two participants. For development use the [training environments](library.md#play-without-loading-the-model) first. Input options are indexed from 0 to 15, with the follower choice changing fastest. Choosing 0 keeps both parts intact and 15 performs both full cuts. Utility here is the mean of the four work credits. A design can pass some conditions while failing others.

```python
from atompile.reducer import benchmark

env = benchmark("artifacts/snapshots/v1/atompile")
runs = list(env.play(lambda obs: 15, lambda obs: 0))
print(sum(x.utility[0] - x.utility[1] for x in runs) / len(runs))
```

Read `reducer_motion` to see individual failures. Use `--replay` on the original host for a fresh integration and a comparison with all archived metrics. A test on another CPU may follow a different trajectory.

```sh
PILE=artifacts/snapshots/v1/atompile
atompile pair "$PILE" artifacts/full-cuts --table reducer_prompts --row 0 --codes 060 157 204 303 400
atompile pair "$PILE" artifacts/full-cuts-run --table reducer_motion --row 60 --replay
```

See [the schema and keys](../cards/atompile.md#four-to-one-transfer).

## Can two gear tracks sustain the motion?

This follow-up began after the failed transfer test. Keep these results outside the benchmark. The model never chose the new span, the extra teeth on parallel tracks or the torque setting. These are engineering changes made using the failures. The objective is a working 4:1 design under the same mechanical limits.

### Short exploratory tests

Run one quarter of the target duration with a positive load, 150 ps per pitch and the original 8 nN limit. Keep start 0, full contact strength and the translating support. An eight-pitch run ends after 1.2 ns, even for a stalled machine.

1. Vary span and axial offset for intact teeth, the motor policy's program 9 and both full cuts. None of the 75 single-track cases passed.
2. Put a second copy of each edited gear 100 Å along its shaft. Both copies rotate together. Shift one contact by a quarter or half a tooth with opposite rotations on mating gears and the opposite axial offset. Treat the shafts as ideal constraints and include the mass and inertia of both gears on each shaft. None of 60 cases passed. The half-pitch program 9 at 122.75 Å and 3.5 Å reached 85.4% late speed and 7.84 nN. It missed only the 90% late speed minimum.
3. Keep program 9 and the half-pitch shift. Test three spans, three offsets, two loads and four input torques, including the original torque. Five of the 72 cases passed. Four applied 10% more torque and one applied 20% more. The delivery denominator includes all positive work by the motor and any decrease in stored energy. The work target stays fixed within a load.

### Full-turn protocol

Freeze the following choices after the eight-pitch tests, before extending any of them. Run all five short successes for the time allotted to 32 pitches at 20, 10 and 5 fs. Keep the original pass rules. Report every result. For a drive to count as repeatable on this test it must pass at all three steps.

Select the highest short-run work credit at each load before measuring the new installations. For 1,080 pN nm use span 122.5 Å with offsets +7 and −7 Å. For 1,620 pN nm use 122.75 Å with zero offsets. Both apply 1.1 times the original torque. Compare four machines on the nominal installation and on eight additional paired conditions at each load.

| Machine | Tracks | Shift | Input torque multiplier |
| --- | ---: | ---: | ---: |
| Single | 1 | 0 | 1.1 |
| Aligned | 2 | 0 | 1.1 |
| Original torque | 2 | 0.5 tooth | 1.0 |
| Staggered | 2 | 0.5 tooth | 1.1 |

Use 20 fs for this comparison. At each load draw eight fresh installations with NumPy's default generator seeded by `[991030, load]`. Each starts on a random odd driver tooth. Independently vary span within ±0.25 Å, axial offset within ±0.9 Å and contact scale within ±1%, rounded to six decimals. Apply the same axial error to both tracks. Use nominal load and speed for the first four, 20% greater load at 120 ps per tooth for two, and the opposite load from rest at 150 ps per tooth for two. Each candidate gets the same allotted duration within a condition.

Count passes and mean target-work credit across the 16 new installations with zero on any failure. Report peak force, input cost and delivered work on successes. The four candidates share the same tooth cuts, pitch and span on each comparison. A change in track count also changes mass, inertia and contact area. The original torque arm isolates the effect of extra motor work on the same two-track design. These are small diagnostic comparisons on one rigid mesh.

### Did any of the short successes last?

**None passed at all three steps.** The [short runs](../reports/reducer-probe.json) use zero-based indices within each screen. The [full measurements](../reports/reducer-turns.json) retain those indices in `trial.candidate`. Here is signed output travel as a fraction of one turn. Only the bold entry passed every gate on that particular simulation.

| Motor index | Load in pN nm | Torque multiplier | 20 fs | 10 fs | 5 fs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 21 | 1,080 | 1.1 | 0.291 | 0.884 | 0.820 |
| 22 | 1,080 | 1.2 | 0.978 | 0.462 | 0.462 |
| 25 | 1,620 | 1.1 | **0.985** | 0.120 | 0.478 |
| 61 | 1,080 | 1.1 | 0.478 | 0.417 | 0.508 |
| 69 | 1,080 | 1.1 | 0.449 | 0.555 | 0.854 |

At 20 fs case 25 reached 7.961 nN and delivered 63.04 eV of load work for 86.25 eV of positive motor work. Its delivery fraction was 73.1%. At 10 fs the peak rose to 8.069 nN and the load received 7.36 eV. At 5 fs the reaction fell below the limit, but late speed reached only 1.7% of target. The step-size check changes the conclusion.

### Fresh installations

All 64 trials failed at least one condition and received zero work credit. The following averages include motion and work through the last measured step of each failed trial, including any slip. They describe the failure modes. There are no common successes for an efficiency comparison.

| Machine | Passes / 16 | Mean turns | Mean positive input, eV | Mean load work, eV | Exceeded 8 nN | Missed late speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 0 | 0.287 | 51.57 | 14.72 | 16 | 16 |
| Aligned | 0 | 0.142 | 26.77 | 6.78 | 13 | 16 |
| Original torque | 0 | 0.502 | 44.37 | 24.80 | 10 | 16 |
| Staggered | 0 | 0.625 | 59.57 | 33.72 | 14 | 12 |

At the same torque the staggered tracks reached more than twice the average travel of a single track. The staggered pair had four runs that met late speed, and all four exceeded the support limit. Adding torque raised mean load work, input cost and the number of overloaded installations. For this pair an optimizer that rewards only rotation could favor an unacceptable design.

### Reproduce the follow-up

Build the [native contact kernels](../scripts/build-contacts.sh) and use the parent manifest digest from the [index](../reports/snapshots.json). Full trajectories from different CPU builds can diverge. The five selected designs stay fixed when replaying them on another host.

```sh
PILE=artifacts/snapshots/v1/atompile
python scripts/reducer_probe.py "$PILE" --sha256 "$PARENT_SHA" --out artifacts/short.json
python scripts/reducer_turns.py "$PILE" --sha256 "$PARENT_SHA" --out artifacts/turns.json
```

Use `--verify-selection runs/reducer-probe` on the original machine with the second command to check selection against the eight-pitch files. The [independent tests](../tests/test_reducer_diagnostics.py) recompute work, safety gates and credit without the original snapshot.

## Can a flywheel prevent the stalls?

The staggered gears sometimes ran near the right speed before slowing almost to rest. A mass on the driver shaft could carry the drive through a difficult engagement. It also costs material, draws power during acceleration and may simply spend energy stored at startup.

### Exploratory choice of operating points

Use the moment of inertia of one intact S16 or S32 wheel, rotating on the input shaft outside contact range. The shafts are still ideal. There is no bearing friction or shaft bending in this model. Keep both active tracks unless specified otherwise.

- In 36 short trials, adding inertia at the previous torque settings gave no new passes. These trials crossed three geometries, one or two tracks, two input torques and three inertia settings.
- With the S32 inertia and a higher constant torque, three of 12 exploratory full-duration runs passed at 20 fs. For each row below this was the only pass among torque multipliers 1.2, 1.3, 1.4 and 1.5. Each multiplier acts on one quarter of the requested load.

| Case | Cuts | Span | Axial offsets | Load | Multiplier | Input |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 9 | 122.75 Å | 0 Å | 1,620 pN nm | 1.2 | 486 pN nm |
| B | 15 | 121.25 Å | 0 Å | 1,620 pN nm | 1.4 | 567 pN nm |
| C | 9 | 122.50 Å | ±7 Å | 1,080 pN nm | 1.3 | 351 pN nm |

### Matched flywheel protocol

Freeze these three designs before refining or disturbing them. Compare each design with and without its added S32 mass, holding the two active tracks, contact widths, input torque, load, initial angles and target speed fixed. Account for the change in kinetic energy of the input assembly. Retain the 8 nN limit and every pass criterion in the earlier torque test. Record actual load work, positive motor work and energy drawn from storage, including on the rejected cases.

1. Repeat the nominal 32-pitch test at 20, 10 and 5 fs. Count a nominal success only if all three pass. If one does, extend both members of that pair to 96 pitches at 10 fs without resetting angles, velocity or energy.
2. Use eight new disturbances for each design. Draw the common eight using the same rule as the first [full-turn protocol](#full-turn-protocol) with a new NumPy seed of 991031. Use the same draws across A, B and C. Slots 1–4 use the original positive load, 5–6 use 20% more load and 120 ps per pitch, and 7–8 reverse the load and start from rest. Retain the multiplier, including when reversing. Integrate all 48 trials for 32 target pitches at 20 fs. Repeat the first of each kind at 10 fs.
3. Compare mean target-work credit and pass counts over the 24 matched installations. Include the failures with zero credit. Compare delivery only for matched successes. Report the finer-step agreement separately. These results describe the tested installations of one family. The language model supplied the cuts of program 9. It never selected the other design parameters or the flywheel.

Represent the added wheel by the same 63,886 sites as the original S32, 100 Å behind the input gear. Prove that all of its sites lie farther from the active tracks along the shaft than the largest possible interaction cutoff. Check the polar moment against the combined atom list and a short direct trajectory before using the smaller active contact list.

### Refinement after the matched comparison

The coarsest step gave four successes on disturbed installations. The nine installations preselected for a 10 fs repeat contained none of them. Both of the longer drives exceeded the support limit. To test whether any result survives time refinement, repeat the outstanding 15 disturbed pairs at 10 fs and **all 24 disturbed pairs at 5 fs**. Retain the earlier nine pairs at 10 fs. Repeat both 96-pitch designs and their controls at 5 fs. Keep the original 20 fs comparison separate.

On a second computer, repeat the four disturbed pairs where the 20 fs run gave a pass on the first host, at 10 and 5 fs. Repeat the long case B and its control at 10 fs because it alone passed one nominal turn at all three steps on both computers. These checks target reproducibility and do not estimate a new success rate.

### Resolve the three-turn support discrepancy

On the first host, the 96-pitch design B exceeded 8 nN at 10 fs and stayed below it at 5 fs. On the second host the 10 fs run also failed. Fix one further check for B with and without the flywheel. Repeat 10 and 5 fs and integrate at 2.5 fs on **both hosts**, in each case for all 96 pitches. Use a temporary build with space for 5,760,000 steps. Repeat every earlier overlapping run in this build and check agreement with its host's original measurements. The v1 build stays unchanged.

Retain the peak reaction in each of three equal 4.8 ns intervals and the number of samples above 8 nN. These intervals correspond to requested rotation times. Actual revolutions can differ. At the worst support event in each interval recompute every contact with the passive mass present. A pass at a smaller step alone cannot establish robustness. Do not keep changing the time step in search of a favorable answer.

## Did the extra inertia help?

On this fixture **case B went from a quarter of a turn to nearly a full turn** in the nominal 32-pitch test. It also passed three disturbed placements at all three tested time steps. The flywheel did not rescue the overload or reverse starts. It failed to give a consistent three-turn result.

The [CSV](../reports/flywheel-trials.csv) gives the inputs, work, motion and individual failure checks for every trial. The [report](../reports/flywheel.json) links the measurement files, builds, setup checks, independent contact measurements and numerical repeats. The 270 rows cover 217 physical settings. Three pilot measurements were reused in the paired comparison. Counting each setting once per build gives 267 trajectories and 178,848,000 integration steps.

| Nominal B at 10 fs on Mac | Without wheel | With S32 |
| --- | ---: | ---: |
| Atoms | 134,344 | 198,230 |
| Initial input kinetic energy | 0.028 eV | 3.054 eV |
| Initial output kinetic energy | 0.368 eV | 0.368 eV |
| Positive work from motor | 62.448 eV | 85.121 eV |
| Decrease in stored energy | 0.382 eV | 0.254 eV |
| Work delivered to load | 17.960 eV | 70.571 eV |
| Output turns, magnitude | 0.234 | 0.958 |
| Peak support reaction | 17.275 nN | 7.185 nN |
| Pass | No | Yes |

The extra rotor brings 63,886 atoms and 3.026 eV of initial rotational energy to a warm start at this speed. The delivery metric charges positive motor work and net depletion of storage. It gives B a fraction of 0.8266 with the wheel. The motor torque is identical for both runs. Motor **work** changes with angular travel. The comparison includes neither real shaft and bearing losses nor the cost of repeatedly starting and discarding the retained energy. All 24 matched disturbed cases failed without the wheel, so the planned comparison of delivery on joint passes has no observations.

| Step on Mac | Pairs | Passes with S32 | Passes without | Mean credit with S32 | Mean credit without |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 fs, primary | 24 | 4 | 0 | 16.67% | 0% |
| 10 fs | 24 | 3 | 0 | 12.50% | 0% |
| 5 fs | 24 | 4 | 0 | 16.67% | 0% |

The passing pairs that persisted were B in slots 2, 3 and 4. They repeated on Linux at both finer steps. C at slot 3 passed at 20 and 5 fs on Mac and failed at 10 fs. None of the nine pairs chosen in advance for an initial 10 fs repeat passed at either 20 or 10 fs. The positive results appeared in the other 15 pairs. The choice of wheels and layout came from the engineering study. The cuts of the most consistent case, B, are the fixed full cuts of program 15.

**One requested revolution.** At nominal mounting, B passed 32 pitches at 20, 10 and 5 fs on both machines. A passed all three on the Mac. At the two finer steps on the Spark its late speed was about 88% of target, below the 90% minimum. C passed only the coarsest test on both machines.

**Three requested revolutions.** Each case ran for 14.4 ns without resets. At 10 fs A and B both overloaded the supports. At 5 fs A still failed and B passed on the Mac. The table shows the largest support reaction during each successive 4.8 ns, in nN. The time windows are fixed by the requested rate. The measured number of turns is independent.

| B with S32 | Step | First | Second | Third | Turns | Late speed | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac | 10 fs | 7.185 | 9.299 | 7.813 | 2.869 | 97.25% | No |
| Mac | 5 fs | 7.376 | 7.821 | 7.873 | 2.888 | 97.79% | Yes |
| Mac | 2.5 fs | 7.023 | 8.755 | 7.586 | 2.748 | 88.55% | No |
| Spark | 10 fs | 7.185 | 9.299 | 7.813 | 2.869 | 97.25% | No |
| Spark | 5 fs | 7.381 | 7.822 | 7.426 | 2.869 | 96.54% | Yes |
| Spark | 2.5 fs | 7.023 | 8.755 | 7.147 | 2.746 | 88.40% | No |

At 2.5 fs both builds recorded **1,110 samples over the 8 nN limit** on the input support. Every overload occurred in the second interval, with the largest near 8.579 ns. The 10 fs runs also overloaded that support in the second interval, with 123 samples over the limit. The finer runs missed the 90% late speed requirement as well. Each interval contains many correlated samples. These counts measure time above the limit and do not describe independent failures. The 5 fs successes are too sensitive to the step size for us to claim a robust three-turn reduction.

### Inspect the atoms and poses

[The geometry export](../scripts/flywheel_geometry.py) places two gear tracks 100 Å apart. Its added flywheel turns with the input and shares the input axis. The three input rotors and two output rotors are independent groups of atoms, with each shaft represented as a rigid constraint. They have no covalent connections between groups.

The [reader](../scripts/check_flywheel.py) checked **199,254 atoms and 335,352 bonds** for A and **198,230 atoms and 333,832 bonds** for B. It matched both text formats with the initial placement, then recomputed all contacts with the full five rotors at 4,803 measured poses of A and 4,805 of B. These are the 32-pitch, 10 fs trajectories on the Mac. The smaller active contact list and full-geometry calculations agreed within tolerance. In separate checks of each case, the full and reduced moments agreed and all 65 samples of the short reference integration agreed. The largest numeric difference across those channels was below 10⁻⁸ in their native units.

Use `assembly.xyz` for coordinates, `assembly.mol` for coordinates and bonds, or load the NumPy files below. The compressed representation stores the atomic geometry once. Per-pose angle and translation fields recover the coordinates without writing hundreds of millions of atom rows.

```python
from pathlib import Path
import numpy as np

case = Path("artifacts/examples/flywheel-B-32-10")
with np.load(case / "geometry.npz", allow_pickle=False) as g:
    z, body, shaft = g["numbers"], g["body_angstrom"], g["shaft"]
    bonds = g["edges"]
with np.load(case / "motion.npz", allow_pickle=False) as m:
    peak = np.maximum(m["driver_nn"], m["output_nn"]).argmax()
    a, b, d, h = m["poses"][peak]
    print(m["steps"][peak], dict(zip(m["columns"], m["samples"][peak], strict=True)))

angles = np.where(shaft == 0, a, b)
c, s = np.cos(angles), np.sin(angles)
x, y, height = body.T
xyz = np.column_stack((c*x - s*y, s*x + c*y, height))
xyz[shaft == 1] += [d, 0, h]
print(len(z), len(bonds), xyz.shape)
```

The poses include endpoints, regular 1 ps samples and any additional extrema needed for the checks. Use the stored time or step column for interpolation. Neither the array row number nor the nominal gear ratio is a clock.

### Reproduce the matched trials

Use the [v1 dataset pin](../reports/snapshots.json), the project checkout and a working build of both contact kernels. Run the first block on the first host. The longer integration scripts copy the solver into a temporary directory, increase the step bound and rebuild there. The normal kernel keeps its original limit.

```sh
snapshot=artifacts/snapshots/v1/atompile
pin=$(python -c 'import json; print(json.load(open("reports/snapshots.json"))["snapshots"]["atompile"]["sha256"])')
out=artifacts/flywheel-study
mkdir -p "$out"
for mode in short pilot paired
do
  python scripts/flywheel.py "$snapshot" --sha256 "$pin" --mode "$mode" --out "$out/fly-$mode.json"
done
python scripts/flywheel_refine.py "$snapshot" --sha256 "$pin" --out "$out/fly-refine.json"
python scripts/long_flywheel.py "$snapshot" --sha256 "$pin" --out "$out/fly-long.json"
python scripts/long_flywheel.py --convergence "$snapshot" --sha256 "$pin" --out "$out/fly-convergence-mac.json"
for name in A B
do
  example="$out/flywheel-$name-32-10"
  python scripts/flywheel_geometry.py "$snapshot" "$example" --case "$name" --sha256 "$pin"
  python scripts/check_flywheel.py "$example" --out "$out/check-fly-$name.json"
done
```

On the second host use the same shell variables and the same snapshot. Keep its results separate until consolidating.

```sh
python scripts/flywheel_repeat.py "$snapshot" --sha256 "$pin" --out "$out/fly-nominal.json"
python scripts/flywheel_refine.py "$snapshot" --sha256 "$pin" --recheck --out "$out/fly-recheck.json"
python scripts/long_flywheel.py --convergence "$snapshot" --sha256 "$pin" --out "$out/fly-convergence-linux.json"
```

Place all nine trial files and both geometry audit files together, then run `python scripts/flywheel_report.py "$out" --examples "$out" --out "$out/summary"`. The report checks that the exploratory selection matches the saved cases and that settings agree before comparing the measurements. A new build that selects different cases needs a separate report.

## Can the output support reduce the loss?

The earlier B drive lost 14.80 eV at the sliding support in the nominal one-turn run at 10 fs. The extra rotor shortened the stall, but peak force ruled out longer operation. Keep the **same** 198,230 atoms, flywheel, gear cuts, track spacing, load and 8 nN limit. The next question concerns the mount and motor. This is a simulation search on B. No language model chooses the spring, damper or drive torque. The [settings](../configs/drive-support.json) specify these additional trials separately from all v1 tests.

### Calibration on nine known installations

Test all 45 combinations of radial stiffness (30, 100 or 300 N/m), damping ratio (0.1, 0.3 or 0.7) and input torque multiplier (1.0 through 1.4 in tenths). These are parameters of the ideal spring and damper. The model contains no atoms representing that support. Keep each combination fixed across the nine B installations from the [matched comparison](#matched-flywheel-protocol). Use 32 requested pitches and 10 fs. Score a success by the fraction of supplied work delivered to the load. Every failure earns zero.

The designer chooses one setting. A challenger chooses three different installations. Half the score comes from the average across all nine, and half comes from the average over the three chosen installations. Pick the setting with the highest score against the strongest challenger, which always chooses the three lowest fractions. Also select by the average across all nine alone. Break ties by the higher overall mean, then lower input gain, lower stiffness and lower damping ratio.

### Test on 32 new installations

Lock the two choices before simulation. Compare them to B's original settings and two controls. One changes only the torque multiplier to the selected value from the challenge. The other changes only the spring and damping. Combine identical choices before simulation. Use four fresh blocks of eight draws from the earlier installation distribution, sharing the same perturbations across settings. Each block contains four ordinary starts with errors, two faster overloads and two cold reversals. Test all of them at both 5 and 2.5 fs.

The primary comparison is the challenged setting minus original B in mean delivery including failed starts at 5 fs. Show the 5th and 95th percentiles of 8,192 paired resamples within the three installation types. Also report common passes, delivery on them, support heat and peak force. Compare powered work and speed to ensure an apparent benefit is not simply obtained by reducing motion. The sample covers one machine and a selected range of errors.

Extend the challenged choice and the original to 96 pitches at 10, 5 and 2.5 fs on the nominal installation and the first new installation of each type. Do this regardless of success at 32 pitches. Do not reset the shafts. The installation cases are shared, so these extra durations and time steps cannot increase the count of independent draws.

### Calibration result

The 45 settings led to 32 passes in 405 calibration trials. All 45 missed at least three conditions. The challenger can always select three failures for a single fixed setting, leaving the uniform mean to determine the ranking. The best choice couples a 30 N/m support to a damping ratio of 0.7 while keeping B's 1.4 torque multiplier. The uniform choice and support-only control give the same machine. The gain-only control duplicates the original.

| Calibration on B | Passes | Mean delivery with failures | Nominal | Mounting errors | Overloads | Reversals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 4/9 | 36.24% | 1/1 | 3/4 | 0/2 | 0/2 |
| Selected | 5/9 | 45.00% | 0/1 | 4/4 | 0/2 | 1/2 |

The selected setting had a nominal late speed of 89.71% of target. The minimum was 90%. Its two overload trials reached 9.93 and 11.19 nN and missed the clearance gate. Neither design can deliver reliably across the calibration set. This motivated the separate design and torque study below.

### Did the softer support help?

We cannot establish an improvement. The [557 trials](../reports/drive-support.csv) include 405 calibration runs, 128 one-turn comparisons and 24 longer runs. The [report](../reports/drive-support.json) covers 437,416,366 integration steps. On the 32 new starts the primary change in credited delivery was +2.37 percentage points. The paired resampling range was −10.50 to +15.36 points. The change reversed to −2.85 points at the finer time step.

| One output turn | Mounting errors | Overloads | Reversals | Passed | Delivery with failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original B, 5 fs | 10/16 | 0/8 | 1/8 | 11/32 | 28.13% |
| Softer support, 5 fs | 11/16 | 0/8 | 1/8 | 12/32 | 30.50% |
| Original B, 2.5 fs | 12/16 | 0/8 | 0/8 | 12/32 | 30.80% |
| Softer support, 2.5 fs | 10/16 | 0/8 | 1/8 | 11/32 | 27.95% |

Only six installations passed with both supports at 5 fs. On these six, changing from the original support to the softer one increased mean support heat from 15.00 to 15.45 eV and peak reaction from 7.15 to 7.23 nN. Mean positive input work fell from 84.47 to 82.99 eV. Speed fell from 95.19% to 93.43% of target. Delivered fraction fell from 82.32% to 81.48%. On the seven common passes at 2.5 fs all five measures changed in the same directions.

Only one of the 24 three-turn runs passed, the original B in the nominal 5 fs test. In the corresponding 2.5 fs run the softer support reduced the peak from 8.755 to 7.563 nN, crossing below the 8 nN limit. But late speed fell from 88.40% to 86.67% of target. Both were short of the required 90%. Treating the reduced peak alone as a success would reward a slower drive.

With the checkout alone, `pytest -q tests/test_flywheel.py` rechecks the trial schedule, work, admissibility, controller selection and primary estimate using the CSV. To regenerate the report with the raw runs, use `python scripts/support_report.py --out reports`. The two computers produced byte-identical summaries and trial tables from those runs.

## Can a different layout and torque schedule survive more starts?

This is a new [simulator game](../configs/reducer-game.json). It uses findings from the completed support calibration. Keep the new random seeds for validation and testing disjoint from the installations used above. These policies solve a small mechanical game. They do not update the language model or change the original 4:1 benchmark.

- Keep the same 198,230 atoms and tooth cuts as B. Compare 24 layouts using three spacings, two opposite axial offsets on the two tracks, two tooth staggers and both support settings. Use the four input torque multipliers 1.2, 1.3, 1.4 and 1.5. Charge the complete positive motor work and net drawdown of stored energy. Assign every failed trial zero delivery.
- A fixed policy selects one layout and a single torque multiplier. A scheduled policy keeps one layout but can use separate gains for the three commanded loads, +1,620, +1,944 and −1,620 pN nm. These commands are known before startup. No policy may read the mounting errors, starting tooth or measured outcome before acting. Torque stays constant throughout a run.
- On the nine familiar calibration installations, generate all 864 measurements over 32 pitches at 10 fs. Reuse the 54 matching cases only after checking the simulator, inputs and readings. This gives 96 fixed and 1,536 scheduled policies. A challenger selects one of 84 triples of distinct installations. The payoff is half the uniform mean and half the mean on that triple.
- Use 16,384 simultaneous self-play updates of the same entropic mirror-prox solver for both games. Check its average strategy against a linear program. A mixed policy describes a distribution over designs. Choose a single build by shortlisting the strongest pure policy against its worst triple and the two remaining policies with highest average probability. Break ranking ties in ascending order of the parameter tuples. Keep the fixed and scheduled searches separate.
- Select among each shortlist on the nominal case and two new blocks of eight starts each at 5 fs. Use half the overall mean plus half the mean of the six worst deliveries. Break ties by overall mean, then ascending parameter tuple. Lock both decisions before testing.
- Compare both finalists and B on 32 new starts at 5 and 2.5 fs. Keep the nominal case separate. The primary measurement is the difference in delivery including failures at 5 fs, scheduled minus fixed. Resample 8,192 times in pairs within the three installation types. These two policies can choose different layouts. Their contrast is the effect of allowing the larger menu in the complete selection process.
- Run all three choices for 96 pitches at 10, 5 and 2.5 fs on the nominal case and first new installation of each type, without resetting the shafts. Combine physically identical measurements. Record differences across time steps, even when the primary score improves.

### What survived development?

Only 111 of 864 runs passed. The hardest installation was the first reverse start. **One of the 96 fixed settings passed it**, compared with ten on the other reverse start. Each overload had just three passing settings. The 495 late-speed failures included cases in which the shafts barely moved.

| Development result | Fixed | By commanded load |
| --- | ---: | ---: |
| Policies | 96 | 1,536 |
| Distinct vectors of nine scores | 45 | 111 |
| Policies with no passes | 52 | 776 |
| Largest pass count | 6/9 | 7/9 |
| Best single policy against a challenger | 27.92% | 46.32% |
| Value allowing a random choice of policy | 34.09% | 46.32% |
| Gap between the two players' best responses after self-play | 0.035 points | 0.070 points |

Both best single policies used 121.55 Å between axes, 3.5 Å axial offset, a 0.46 tooth stagger, 100 N/m stiffness and 0.3 damping ratio. Starting from a gain of 1.4, reducing only the overload gain to 1.3 let the second overload pass. The first overload still reached 8.68 nN and missed clearance. On the first reverse start, throughput was 0.50% of target and the late speed was close to zero. Even a passing installation came within 0.000032 of the 0.68 minimum normalized clearance. These results select candidates for the next round. The nine starts are familiar to the search.

### What changed on the next 17 starts?

The six policies on the two shortlists required 76 distinct 5 fs runs. All 76 completed and 22 satisfied every limit. No policy passed a reversal. The worst six scores were zero for **every** policy, so the validation rule reduced to a comparison of mean delivery with failures included.

| Policy | Nominal | Mount errors | Overload | Reverse | Mean delivery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed development winner | 1/1 | 4/8 | 0/4 | 0/4 | 24.93% |
| Scheduled development winner | 1/1 | 4/8 | 1/4 | 0/4 | 29.88% |
| Scheduled validation winner | 1/1 | 7/8 | 0/4 | 0/4 | 39.94% |

The fixed winner stayed the same. The best two scheduled choices changed the stagger to 0.50 and reduced the overload gain to 1.2. They differed only in reverse gain, either 1.2 or 1.3. Since every reversal failed, the tie rule selected 1.2. The additional ordinary passes come from the change in gear layout. Both selected policies still use 1.4 on those starts. The [speed controller study](feedback.md) uses the selected half-tooth configuration, while the [parking study](#does-the-angle-at-rest-matter) keeps the fixed 0.46-tooth design.

### Did the new policies beat the reference?

The scheduled design beat the fixed design by **10.67 percentage points** of delivery on 32 new installations at 5 fs. The 5th and 95th percentiles of the 8,192 paired resamples were +0.09 and +21.22 points. The original design B had the highest primary score. Its two extra passes disappeared at 2.5 fs.

| Design | Mount errors | Overload | Reverse | Passes | Mean including failures | Mean on passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed, 5 fs | 9/16 | 0/8 | 1/8 | 10/32 | 26.24% | 83.97% |
| Scheduled, 5 fs | 14/16 | 0/8 | 0/8 | 14/32 | 36.91% | 84.36% |
| B, 5 fs | 14/16 | 0/8 | 2/8 | 16/32 | 40.99% | 81.97% |
| Fixed, 2.5 fs | 9/16 | 0/8 | 1/8 | 10/32 | 26.24% | 83.97% |
| Scheduled, 2.5 fs | 14/16 | 0/8 | 0/8 | 14/32 | 36.91% | 84.36% |
| B, 2.5 fs | 12/16 | 0/8 | 2/8 | 14/32 | 35.70% | 81.60% |

All three passed the separate nominal check at both resolutions. The two selected policies shared eight passing installations at 5 fs. On those eight, the scheduled policy delivered 84.19% and the fixed one 84.05%. The additional passes account for nearly all the difference. Six installations switched from fail to pass and two went the other way. All six gains were at the ordinary load, where both used the **same torque**. This points to the stagger change. Nothing in these results shows a benefit from lowering torque on overload or reverse.

The fixed and scheduled policies kept exactly the same pass sets with the smaller time step. B lost starts 17 and 28. Its peak reactions on these starts rose from 7.12 and 7.26 nN to 8.16 and 8.12 nN, exceeding the 8 nN limit. At start 17 its late speed fell to 85.94% of target. The order of B and the scheduled winner depends on the time step.

For three continuous output turns the scheduled design passed the nominal case and the first ordinary installation at all three time steps. The fixed design passed only the nominal case. B passed the ordinary installation throughout and the nominal one only at 5 fs. **No design passed the three-turn overload or reversal.** These four cases measure duration on a small subset. They are not an estimate of the failure rate over all starts.

The [report](../reports/reducer-game.json) covers 1,174 measurements. Of those, 1,118 required new integrations, totaling 824,928,000 time steps. The Mac and Spark recovered identical reports and [CSV readings](../reports/reducer-game.csv). Replay the policy search using just this checkout. The tests recompute the mechanics, load selection and paired estimates. For the full reconstruction with raw files run `python scripts/reducer_report.py --out reports`.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/reducer_replay.py
pytest -q tests/test_flywheel.py tests/test_reducer_game.py
```

To try a different solver, call `reducer_replay.game("fixed")` or `reducer_replay.game("scheduled")` with `scripts` on the Python path. This returns the ordered settings, ordered triples and payoff matrix for development. The game loader rejects test measurements.

## Does the angle at rest matter?

On the first reverse start, the output initially moved the right way, rolled back and oscillated around a fraction of a tooth. The [fixed development design](#what-survived-development) made 0.14 pitches of progress in 900 ps. Cutting torque during rollback failed to free the drive in short exploratory runs. Changing the initial angle of the **same** assembly by a quarter of a tooth gave 3.53 pitches over that interval. This motivated a [separate comparison](../configs/parked-drive.json) of passive starting conditions.

Use both shafts at rest, the constant gain of 1.4 and the same −1,620 pN nm reverse load at 150 ps per pitch. For a parking offset `p` in teeth, rotate the driver and flywheel forward by `p/8` turns and the follower backward by `p/32` turns before finding the local unloaded engagement. The sign convention is positive driver angle even though the command is negative. A quarter tooth is +11.25° on the driver. Keep the original start tooth, both tracks and the contact and support settings. This assumes a choice of assembly angle with zero initial angular velocity. It does not model a brake that parks an already moving drive.

- Calibrate nine choices in eighth-tooth increments from −0.5 through +0.5. Include both familiar reverse starts and seven new installations, sampled as before. Run 32 pitches at 10 fs. Select one fixed angle by the same half-mean, half-worst-three objective as for the support. Break ties by the mean, smaller magnitude of the offset and then smaller signed offset.
- Freeze that choice. Compare it with a quarter tooth and zero on **32 fresh installations**, eight per odd starting tooth. Draw independent errors within ±0.25 Å in span, ±0.9 Å axially and ±1% in interaction strength. Share each installation across the policies. Combine identical actions.
- The primary estimate is the change from zero to a quarter tooth in the mean fraction of input energy delivered, counting failures as zero, over 32 pitches at 5 fs. Report the 5th and 95th percentiles of 8,192 paired resamples within starting tooth. Compare the calibration choice separately. Repeat at 2.5 fs. Also report sensitivity to adding every positive increase in initial contact energy over the zero-offset case to the denominator. This conservative surcharge may count some stored energy twice. The ordinary metric already charges any net drawdown over the run.
- Repeat 5 fs with one uniform parking error within ±0.025 tooth per installation, shared across choices. Extend the first four exact starts, one per tooth, to 96 pitches without resetting at 10, 5 and 2.5 fs. These are sensitivity checks on existing installations.

### Which starting angle survived calibration?

Sixteen of the 81 trials passed. All nine angles passed the second of the two familiar reverse starts. None passed the first. In particular, the quarter-tooth change that cleared the initial stall still reached 8.450 nN and failed the phase test.

| Offset, teeth | Passes / 9 | Mean delivery with failures |
| ---: | ---: | ---: |
| −0.500 | 2 | 18.06% |
| −0.375 | 2 | 18.37% |
| −0.250 | 2 | 18.27% |
| −0.125 | 1 | 9.15% |
| 0 | 1 | 9.08% |
| +0.125 | 3 | 27.52% |
| +0.250 | 3 | 27.64% |
| +0.375 | 1 | 9.19% |
| +0.500 | 1 | 9.16% |

Each choice failed at least three cases. Consequently the worst-three term was zero for every choice. The **quarter-tooth** angle won by 0.12 percentage point of mean delivery over the eighth-tooth angle. Both passed exactly the same three starts. The selected angle matches the one chosen before calibration. Combine them in the test, which requires 128 distinct one-turn runs.

### Which installations started and kept going?

**A quarter-tooth shift reduced stalls from 21 to eight, with a rise in support failures from seven to 13.** At 5 fs the gain in mean credited delivery was 10.34 percentage points, with a paired 90% interval of +2.53 to +18.16. All starts had the same negative command. The [records](../reports/parked-drive.csv) count overlapping failure reasons. Here a stall means final-window throughput below 1% of target in magnitude.

| Check | Original passes / 32 | Shifted passes / 32 | Original delivery | Shifted delivery |
| --- | ---: | ---: | ---: | ---: |
| One turn, 5 fs | 2 | 6 | 5.19% | 15.53% |
| One turn, 2.5 fs | 2 | 7 | 5.19% | 18.16% |
| One turn, 5 fs with parking error | 2 | 5 | 5.16% | 12.95% |

On the primary check the two policies shared only one success. The shifted design gained five passes and lost one. Its six successes all started at teeth 1 and 3. Teeth 5 and 7 still failed in all 16 cases. The surcharge for initial contact energy changed the shifted score to 15.50%. Halving the step preserved all six passes and added one. Adding parking error preserved four and added one.

Neither option passed any of the first four installations at three turns and any of the three time steps. Both already failed these installations at one turn. The [follow-up](../configs/parked-duration.json) extends **all 32** to test durability and checks the peak reaction separately during each turn. It reuses the exact installations and the original 16 three-turn measurements at the two smaller steps. It is an exploratory extension of this test.

Recalculate the [summary](../reports/parked-drive.json) from the [compressed runs](../reports/parked-drive-runs.json.gz) with `python scripts/parking_results.py --verify`. This checks individual charges, gates and selection without running the simulator.

### Did the quarter-tooth advantage last?

**None of the six shifted starts that passed one turn at 5 fs passed three.** Five exceeded the 8 nN limit for the first time during the second turn and one during the third. At the original angle, installation 24 passed at both resolutions. Its three peak reactions at 5 fs were 7.798, 7.842 and 7.893 nN.

| Time step | Offset | Passes at one turn | Passes at three | Three-turn delivery | First overload in turns 1 / 2 / 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 fs | 0 | 2 | 1 | 2.68% | 7 / 2 / 1 |
| 5 fs | +0.25 | 6 | 0 | 0% | 13 / 10 / 1 |
| 2.5 fs | 0 | 2 | 1 | 2.68% | 7 / 2 / 1 |
| 2.5 fs | +0.25 | 7 | 1 | 2.69% | 12 / 10 / 1 |

Each row covers the same 32 installations. The difference in mean delivery after three turns was **−2.68 percentage points** at 5 fs (paired 90% interval −8.05 to 0) and +0.01 at 2.5 fs (−5.36 to +5.40). With the smaller step, shifted installation 12 stayed under the support limit on its second turn at 7.613 nN. The 5 fs peak was 8.202 nN. There was no shifted success common to both steps. The run windows are fixed in time, so a stalled drive still contributes a record in every window.

The shift reduced stalls from 21 to eight at both steps, just as at one turn. At 5 fs all 24 shifted drives that avoided a stall overloaded a support. The [128 runs](../reports/parked-duration-runs.json.gz) include the earlier 16 long measurements. The remaining 112 took 483,840,000 new integration steps. The [CSV](../reports/parked-duration.csv) records the previous verdict and the peaks in each third. Recompute the [results](../reports/parked-duration.json) without a simulator using the last command below.

```sh
python scripts/parking_duration.py --workers 3
python scripts/parking_duration.py --verify
python scripts/parking_endurance.py
python scripts/parking_endurance.py --verify
```

## Does sharing the torque across more tracks help?

**None of 48 three- or four-track trials passed.** This [exploratory screen](../reports/stack-screen.json) used the same three familiar development starts for each setting. At the ordinary and overload starts every design exceeded the support limit. The four designs that stayed below it on reverse failed to get moving.

[Place](../src/nanollm/gears/stack.py) 2, 3 or 4 copies of the same pair along two ideal shafts, with 100 Å spacing. For `n` tracks, stagger each next contact by `1/n` of a tooth. Distribute the axial offsets evenly from one end value to its opposite. Use the same S32 input wheel and load, counting every rotating site. This changes inertia along with contact area. The input torque acts on the whole shaft. Keep the same total support limit of 8 nN and the original 100 N/m support with a damping ratio of 0.3.

For three and four tracks, combine two spans (121.25 and 121.55 Å), two end offsets (0 and 3.5 Å) and two gains (1.3 and 1.4). Use 32 target pitches at 10 fs. The reference uses just one setting at 121.55 Å, 3.5 Å and gain 1.4. It exactly reproduced the preceding game's measurements on these three starts.

| Tracks | Sites | Ordinary peak, nN | Overload peak, nN | Reverse peak, nN | Passes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 198,230 | 6.16 | 10.62 | 7.89 | 1 / 3 |
| 3 | 265,402 | 9.28–12.06 | 11.09–17.40 | 0.64–11.49 | 0 / 24 |
| 4 | 332,574 | 9.30–13.70 | 11.97–16.98 | 9.12–14.23 | 0 / 24 |

The ranges span settings on a single start for each type. The four stalls with low support force were the three-track designs with zero axial offsets. The command called for a positive output turn. They finished between −0.00032 and −0.00014 turn, with only 0.008–0.036 eV dissipated in the load. Low peak force by itself is a poor optimization target.

The [individual measurements](../reports/stack-screen.csv) include work balances, shaft positions, support forces and failure reasons. Recomputing contact at the start and at the largest input reaction from both the entire assembly and the isolated tracks gave a maximum absolute numerical difference below 5 × 10⁻¹⁰ in the respective native units. This checks the contact calculation. It does not exclude sensitivity to integration step, mounting or the particular starts.

```sh
python scripts/stack_screen.py --check
python scripts/stack_screen.py
python scripts/stack_report.py --development runs/reducer-game/development.json
pytest -q tests/test_stacked_rotors.py tests/test_flywheel.py
```

The report uses the original Spark build and the development reference. Its tests can replay the summary checks without the raw files.

## What if the ratio is split between two meshes?

The [three-gear study](free-idler.md) uses an eight-tooth driver, a free 16-tooth middle gear and a 32-tooth output. This changes the direction of rotation. The first design to pass a four-pitch check failed both speed requirements and the reaction limit over the full window.
