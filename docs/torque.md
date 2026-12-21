# When neither shaft has a speed controller

A prescribed-speed motor can apply whatever torque is necessary. At the model's [first proposal](synthesis.md#six-designs-for-one-request), the rigid contact screen needed a momentary 64,388 pN nm even though the useful load was 900 pN nm. Would the same teeth turn under a steady input torque?

## Experiment

Keep both axes rigidly mounted. Give **both** shafts their actual polar moments of inertia and integrate both angular velocities. Apply a steady signed torque to the driver. The opposing load is the same viscous drag as in [the earlier simulation](motion.md#work-and-admissibility). There is no speed servo, torque feedback, angular spring or alignment reset.

For a driver of `a` teeth and follower of `b` teeth, let `r = a / b`. A positive nominal load `L` means positive input motion. If the ideal input speed is `w`, set the load's damping coefficient to `abs(L / (r w))` and the input torque to `r L`. A lossless perfect gear would hold that pace. Tooth contacts can accelerate, slow, reverse or stall either gear. Warm trials start at those velocities with the usual loaded engagement. Trials from rest start at zero torque equilibrium and switch on the motor at time zero. The motor exerts the specified torque even if the driver is momentarily turning backwards.

[The integrator](../src/nanollm/transmission/torque.c) reuses the shared idler contact kernel. It alternates half torque impulses and half angular drifts around the exact decay of the follower velocity. A second implementation recomputes every force from the original atomic coordinates. Tests compare every column and check free acceleration and viscous decay without contact.

## Protocol locked before the gear measurements

The [plan](../configs/torque.json) fixes eight previously chosen pairs. Keep their cuts and mounts. Compare the adjusted decoder against the original first proposal on the same mount. Secondary comparisons cover two adaptive searches, a manual edit with its intact control and two earlier single-mesh winners. The model and hand choices are fixed. These conditions cannot select a checkpoint or a new design.

Use the three nominal periods 29, 41 and 53 ps and four signed loads ±640 and ±1,280 pN nm. For every combination, use each starting driver tooth once. Independently vary span by up to 0.21 Å, axial register by 0.87 Å and contact scale by 0.8%. Share all 96 installations across designs, both initial velocities and a prescribed-speed warm control. Simulate each for **16 nominal pitch times**, independent of actual travel. Use a 0.01 ps step and repeat two installations in every group at 0.005 ps. This gives 2,304 primary trajectories and 576 sensitivity repeats, counting immediate failures.

Require completion, output within 5% of the actual drive ratio, peak phase error at most 0.30 teeth, closest scaled separation at least 0.68, peak support reaction at most 8 nN and the [usual energy check](motion.md#work-and-admissibility). Also require 80–120% of nominal output displacement and 90–110% in the second half. Count a stall as a failure even if the shafts stay aligned. The prescribed control uses the same checks with its driver at the target speed. The primary endpoint is the difference in pass fractions averaged over warm and stationary starts. Resample installations in pairs within signed load and nominal speed for 8,192 draws with a 95% interval.

The exact net input work is torque times angular displacement. Count only positive motor work in the delivery denominator and add any net depletion of contact and **both** kinetic energies. Compare the measured change in stored energy plus drag loss with net motor work. In a rigid conservative model, a constant, forward-moving torque source will naturally score near one on the delivery fraction once it reaches steady operation. Also report the load work divided by the ideal work over the same interval, capped at one for scoring with failures worth zero. Report speed, pass rates and work together. There is no model of internal heating, drive electronics or bearing losses here.

## Steady motor results

[All 2,880 runs](../reports/torque.json) accounted for 220,934,534 integration steps. On the original model's mounting, changing the cut selection with a [correction for the teacher's edit frequencies](synthesis.md#six-designs-for-one-request) took the pair from **0 to 33 passes in 192 steady-motor runs**. The paired gain was 17.2 percentage points with a 95% bootstrap interval of 14.6 to 20.3. Combining warm and stationary results within each installation, the corrected design won 23 times, tied 73 and lost none.

| Fixed machine | Motor already turning / 96 | Motor from rest / 96 | Prescribed speed / 96 | Mean work credit under torque |
| --- | ---: | ---: | ---: | ---: |
| Original proposal | 0 | 0 | 0 | 0.000 |
| Corrected proposal | 21 | 12 | 58 | 0.155 |
| Model-guided search | 3 | 1 | 13 | 0.019 |
| Uniform search | 2 | 1 | 17 | 0.014 |
| Hand edit | 9 | 9 | 14 | 0.084 |
| Intact control for hand edit | 0 | 0 | 0 | 0.000 |
| Earlier beam search, `tip` | 46 | 28 | 67 | 0.354 |
| Expanded search | 37 | 25 | 77 | 0.295 |

Every constant-torque trial reached the scheduled time. The original proposal missed the second-half travel requirement in all 192 runs. The corrected proposal missed it in 111 runs, exceeded the support limit in 124 and violated clearance in 110. A run can fail several checks. Dropping the speed controller changes the ranking of the two beam designs. The difference between them remains uncertain. The expanded design's pass rate was 6.25 points lower under torque, with an interval from −14.06 to +1.56. Halving the integration step changed 17 of 576 decisions across the three motor conditions, including four of 72 for the corrected proposal.

This comparison tests a change to the decoder on one request. The corrected pair uses the same learned weights and mounting as the original. The beam examples use a separate part library. See [the spring study](radial.md) for motion of the shaft center.

## Reproduction

From the project root, use a [portable pair](synthesis.md#six-designs-for-one-request) or the published decisions for all eight arms. The full panel rebuilds both the standalone S8–S16 machines from their five codes and the two beam machines from surface masks. No model weights are needed.

```sh
sh scripts/build-contacts.sh
nanollm torque artifacts/examples/learned-prior --dt 0.01 \
    --report artifacts/motor.json --trace artifacts/motor.npz
python scripts/torque_study.py --prepare
python scripts/torque_study.py --workers 2
python scripts/torque_study.py --verify
```

The default requested speed, external load and support limit come from the pair. Override them with `--pitch`, `--load` and `--support`. Add `--cold` for a stationary start. Use `--pitches` to change the duration, `--gain` to multiply the ideal input torque and `--start` to choose another driver tooth. The compressed archive retains the positions and velocities of both shafts, cumulative load work, contact energy, reaction vector, torques, minimum distance and phase at every step. The torque columns describe the contacts alone. The applied constant is in the report.

Before running the panel we compared the rebuilt rotors with the eight exports used in previous work, checking the mounts, every atom and the bond graph. Repeat that check by supplying `--compare-examples artifacts/examples` to the preparation command if the eight original folders are available.

For the single example above, a steady +450 pN nm at the input drove a viscous follower with a nominal +900 pN nm load at 50 ps per pitch. It completed 800 ps at a peak reaction of 5.92 nN. It delivered 31.12 eV into the load, 88.2% of the ideal work. Over the second half, output travel reached only 85.8% of target, so this run fails the speed requirement despite a delivery fraction of 98.2%. This example has no installation errors and is separate from the randomized panel.

## Data

```sh
python scripts/torque_report.py --check-running
python scripts/torque_report.py
python scripts/torque_report.py --verify
```

The [AtomPile reader](../src/atompile/torque.py) validates the travel, constant torque work, mechanical energy balance and pass decisions from the saved measurements. The optional first command checks all complete groups while a run is active. The last command verifies the typed table and recomputes the report. Include `--torque artifacts/atompile/torque` when packaging both parent studies. See [the data card](../cards/atompile.md#constant-input-torque) for joins and units.

The original simulation receipt indexed sources by basename. The entry for `speed.json` identifies the configuration. To remove the ambiguity, the publication check also pins the report in the pre-run protocol commit `a90bd07` and compares both winning programs with the recorded ones. The archive manifest carries the two paths and their separate hashes in `speed_files`. The raw study and all trial hashes remain unchanged.
