# Dynamic gear evaluation

A rotor can sit in an equilibrium at every input angle and still slip when the input actually turns. This test prescribes the driver angle and allows a rigid output rotor to accelerate under contact torques and a linear viscous load. The axes stay parallel. Neither a gearbox frame nor thermal vibrations are simulated. The [implementation](../src/nanollm/gears/dynamics.py) includes direct force evaluation and a [C neighbor-list path](../src/nanollm/gears/trajectory.c). Tests compare the two implementations.

[Pass criteria](#work-and-admissibility) · [Placement](#what-survived-a-full-cycle) · [Tooth edits](#reshaping-teeth) · [Changing loads](#a-changing-load) · [Flexible gears](#short-flexible-transmission-test) · [Three turns on a large pair](#three-turns-without-a-reset)

## Experiments

Use a compiled contact kernel and the Moore reference data as described in the [README](../README.md). The jobs are resumable by span. Avoid two writers on the same span. The three clocks use offsets of 0, 1 and 3 teeth.

```sh
python scripts/drive_sweep.py P6-P6 B8-B8 S8-S8 S8-S16 S16-S16 B8-S16 B8-S8 S8-H16 H16-S16 S16-S32 --workers 6
python scripts/freeze_motion.py --roles train play validation test
python scripts/moving_report.py
```

Each pair has 25 axis spacings, 13 axial offsets, three tooth registrations, two directions, three torque magnitudes and two speeds. This gives **11,700 trajectories per pair**. Durations are 18 and 54 ps per tooth pitch. Nominal resisting torques at the intended speed are 360, 810 or 1,820 pN nm. Each run starts at its loaded phase with the output moving at target speed. Integrate two pitches in steps of 0.02 ps. These short runs screen for trouble. Cold starts, more pitches and narrower time steps still need independent checks.

Summaries include aborted and unseated runs. A trace samples up to 101 evenly spaced times plus extrema. Each successful step records driver and follower motion, interaction energy, torques, closest reduced distance and reaction. A slip crosses 0.45 teeth of relative phase error. Contact closer than 0.62 times the pair's Lennard-Jones scale stops the run. These are numerical screening limits.

## Work and admissibility

The prescribed driver does positive and negative work. The load dissipates energy. Track the change in the sum of contact and follower kinetic energy. Check net driver work minus delivered load work against that change. Normalize the absolute residual by the largest of positive work, dissipated energy, absolute change in stored energy and 1e−8 eV.

The short-run work fraction divides load work by positive input work plus any depletion of initial stored energy. Preserve its measured value in the data. Small integration residuals can produce ratios slightly greater than one. Clamp to [0, 1] only when computing rewards. The scoring function rejects a relative energy discrepancy above 0.005 or an overshoot above twice that discrepancy plus 1e−8. No missing fraction can earn credit.

For an admissible trajectory, the output ratio must be within 5% of target, closest reduced contact at least 0.68, peak phase error at most 0.30 teeth and peak reaction at most the specified support limit. A positive score combines useful delivery, phase tracking and reaction margin. The requested priority carries 70% and the other two carry 15% each. See [the exact formula](../src/nanollm/gears/kinetic.py). A completed run violating the limits scores below zero. A slip or collision scores below any completed run. Time to failure breaks ties among aborted designs. Report the individual failure reasons too.

## Comparing the screens

The [paired survey](../reports/moving.json) contains 117,000 two-pitch runs over 357,333,771 integration steps. Of these, 82,514 completed and passed the work-balance checks. The simulator stopped 32,492 at the contact limit and 1,718 for slip. Another 276 were blocked at initialization. Completion alone leaves open whether the trajectory met the mechanical criteria.

Match the same 9,750 placements and six signed loads at a common support limit of 8 nN. Of 58,500 cases, 31,611 passed the static criteria. The two speeds repeat those cases. The static screen follows the full tooth cycle and the moving screen covers two pitches. Their criteria also differ. This comparison asks how well one screen predicts the other under their respective rules.

| Time per pitch | Pass both | Pass only static | Pass only moving | Pass neither | Moving pass among static passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 18 ps | 8,659 | 22,952 | 4,639 | 22,250 | 27.4% |
| 54 ps | 19,232 | 12,379 | 8,247 | 18,642 | 60.8% |

Among cases that passed static screening and completed in motion, median peak moving reaction was 9.06 times the static maximum at 18 ps and 4.34 times at 54 ps. The ratios use matched pairs of observations and omit aborted trajectories. Reported pass rates include every case. No thresholds changed after this comparison.

## Contest

Use the same placements and entire-pair holdouts as for static screening. A brief provides one central trial. Each of the 75 actions faces all 36 combinations of nominal and neighboring axial and radial positions, two speed settings and nominal or next higher torque. A central point's transverse step is 0.15 Å for P6–P6 and 0.25 Å elsewhere. Axial probes use 1 Å. Challenge the sign of load by assigning signed nominal briefs.

The teacher maximizes nominal score. The policy contest uses 25% nominal, 25% mean and 50% worst-case score. Keep requests with no physically admissible action, and report how often a solution exists along with success conditional on that opportunity. An action chosen by a teacher may still fail. Train and self-play draws use disjoint brief IDs. The whole 32-tooth mesh belongs to the final test.

This extension is separate from [the two-checkpoint comparison](comparison.md). Only the selected base can receive dynamic supervision. Avoid reading validation or test outcomes while calibrating this simulator. The first thresholds and failure shaping were developed using the six-tooth training pair.

## A five-call editor

The [sequential environment](../src/nanollm/search/env.py) supplies an immutable request and an initially empty history. Every legal move consumes one call to evaluate a placement over the task's stress conditions. A call returns nominal, mean, worst and aggregate scores, the fraction of conditions satisfied and the all-conditions flag. It cannot reveal scores for a different action. Calls denote evaluations of precomputed scenario sets. Each set costs more than one individual physics calculation.

```python
from pathlib import Path
from atompile.curriculum import examples
from nanollm.search.env import Episode

brief = next(examples([Path(".local/trial/gear/train.parquet")]))
episode = Episode.from_example(brief, budget=5)
state = episode.step("220")
print(state.best, len(state.legal), state.remaining)
```

The optional learned editor has access to typed dimensions, grid coordinates, placement options and the single rounded reference observation already in a gear request. It compares new placements with earlier ones using separation, axial offset or sleeve length, and tooth or sleeve registration. The language model can propose the first move. The remaining moves come from a separate small network trained by `OMP_NUM_THREADS=2 python scripts/train_editor.py`. Keep the standalone editor and the language-assisted combination separate in reports.

The [recipe](../configs/edits.json) starts with nominal utility regression and soft targets. Then two players race to improve the best measured design over five calls. At each call compare the best designs so far using the same signed margin as the single-move league. The return is the sum of future payoffs divided by five. Four independently sampled trajectories per problem provide a leave-one-out baseline. For half the episodes both sides receive the same random first proposal to revise. A forced move receives no sampled policy gradient. Include a test of disabling feedback with the same starting policy and budget.

Select by validation utility averaged over the five budgets, then equally over geometries within each family. Family weights are 31.25% each for the two gear experiments and 37.5% for bearings. The final editor uses the supervised checkpoint if no league epoch improves it. Select and lock before measuring test results.

After the language model's primary test run, execute `OMP_NUM_THREADS=2 python scripts/evaluate_editor.py`. For each language policy, compare its own ranking with the same first proposal followed by four feedback-informed edits, four blind proposals or four random draws. A blind proposer excludes already tested moves but cannot see the scores. Also run both supervised and selected standalone editors. The [random control](../src/nanollm/search/audit.py) integrates exactly over ordered distinct draws. For tied best scores the earliest design wins.

Record the best utility, whether the search visited any design that passed every constraint, and whether the design actually returned passed them all. A good average can occasionally compensate for a failed condition in the ranking. Keep the unconditional rates and separately show the rates restricted to requests with at least one feasible design.

The [locked editor](../reports/editor.json) has 6,954 parameters. It played 624,384 training duels. These means use the 1,232 validation requests for checkpoint selection.

| Greedy editor | First call | Second call | Fifth call | Mean over five budgets |
| --- | ---: | ---: | ---: | ---: |
| Supervised epoch 6 | 0.0043 | 0.0503 | 0.1089 | 0.0682 |
| League epoch 8 | 0.0204 | 0.0901 | 0.1361 | 0.0972 |
| Same league policy without observed scores | 0.0204 | 0.0785 | 0.1364 | 0.0933 |

Much of the improvement survives hiding the earlier evaluations. Feedback helped most on the second call. By the fifth the two utility scores were within 0.0003. The full policy visited a feasible solution on a weighted 58.56% of requests versus 58.34% without scores. Use the separate held-out comparisons to assess generalization.

### Five calls on held-out machines

The [held-out comparison](../reports/revision-test.json) covers 2,432 machine requests with the same family and geometry weighting. The third column measures feasibility of the design actually returned. The last column restricts that rate to requests with a feasible move.

| Proposals | Final utility | Returned feasible | Where solvable |
| --- | ---: | ---: | ---: |
| Uniform without replacement | −0.03052 | 49.29% | 82.16% |
| Supervised 120B ranking | −0.00154 | 54.07% | 90.12% |
| Self-play 120B ranking | +0.02806 | 55.99% | 93.33% |
| Editor alone | **+0.06204** | 57.42% | 95.71% |
| Self-play opening, editor without scores | +0.06068 | 57.39% | 95.66% |
| Self-play opening, editor with scores | +0.06199 | **57.78%** | **96.31%** |

The standalone editor and the combined policy have essentially the same mean utility. The combined policy returns slightly more feasible designs. For this short-screen benchmark the specialized editor is a strong low-cost baseline. Neither the small differences between the two nor the small effect of withholding the scores establishes a reliable advantage for the combined policy.

## A mounted example from Moore's archive

The [reference mount](../reports/beam-reference.json) comes from `Diamondback Blocks/assemblies/clip in gears/gears_on_beam.mmp`. Each gear rim has bonds to two bushings. Recover the complete connected subassemblies, identify their tooth phases and match every atom by element and nearest position over every possible tooth register. Reject an ambiguous assignment, a broken bond or any mismatch between the two bond graphs. The maximum positional difference from the library parts was 0.0395 Å. Use the coordinates in the assembly itself. The reconstructed pair matches its stored positions to within 1e−10 Å.

The [fixed case study](../configs/beam.json) uses a training-family pair in a different starting orientation. The exact request is outside the supervised and play samples. It is a case study of mounting changes, separate from the whole-pair test. The rotation axes are parallel to CAD z and pass through the mean transverse coordinates of each rotor. Axial zero uses the outer 10% of sites by radius. The starting phase of the small rotor is unchanged in every comparison. The original has 77.549 Å axis spacing, 1.986 Å axial offset and a noninteger register relative to the isolated parts.

```sh
python scripts/beam_test.py original 220 --workers 2
python scripts/beam_relax.py cad original 220 --maxiter 3500
```

The panel requests 16 pitches, one follower revolution at the intended ratio. The nominal speed is 54 ps per pitch at 810 pN nm. Use the same seating procedure on all candidates. The cold exact case starts at the specified angles with both rotors at rest. The other cold starts seat at zero load. Warm starts seat against the intended load. Cases include time-step refinement, reversal, non-grid offsets, speed changes and a 1% perturbation to the contact lengths. These cases are deliberately challenging and correlated. Their success fraction is not a service reliability estimate.

The beam and pins are omitted. Changing spacing requires supports at the new centers. No claim of fit in the existing frame is implied. The compliance check uses AIREBO at the initial CAD pose or the highest-reaction frame of a nominal run. Fix all four bushings and minimize the energy of both rims, then release the force constraints for a single measurement. Evaluate the total force on the follower and torque about its shaft. Report the terminal force norm even when the minimizer stops early. This probes local relaxation without simulating flexible transmission.

## Long runs and additional designs

Test the unchanged CAD axes, central grid choice and best short-run program. For a new proposal, add its three-digit code to the first two commands. The report can also take one or more design directories from the [inference command](training.md#using-an-adapter). All placements receive identical test conditions.

```sh
python scripts/beam_test.py original 220 440 --workers 2
python scripts/beam_relax.py cad original 220 440 --maxiter 3500
python scripts/refine_beam.py cad original 220 440
python scripts/tandem.py screen
python scripts/tandem.py panel
python scripts/beam_report.py --tandem .local/tandem --relax .local/relax-beam
```

The separate CG refinement restarts at the final FIRE positions. First check that the unconstrained forces match the preceding dump. Fix the same bushings, minimize using a quadratic line search, then measure all forces including those at the supports. A lower energy alone does not establish convergence. A free-atom force norm above 0.01 eV/Å leaves the reported load response provisional.

The [tandem experiment](../scripts/tandem.py) compares two gears with four. Its second pair uses displaced teeth on the same shafts and changes the follower inertia. This spends twice the rotor material. The first stage ranks designs under four cases. For each track count the leading design then faces the full panel. This exploratory search uses a training geometry. Its results never determine a checkpoint.

### What the trained model changed on the beam

The [first pick](../examples/recordings/drive.json) was 302. The next four by probability were 202, 301, 220 and 201. A two-pitch screen of those five chose 301. Starting with 302 and using the small editor for the next four gave 441, the same placement the editor chose on its own. The editor used a different sequence of proposals.

[The panel](../reports/beam-panel.json) has 16 conditions per distinct placement. Only the 1,350 pN nm overload passed for any of the three new mounts. The table gives the nominal reaction and work for 810 pN nm. Finishing the nominal turn did not ensure acceptable operation. Every peak exceeded the requested 8 nN. The unmodified axes gave a collision after 42.08 ps.

| Policy | Mount | Finished | Passed | Peak force, nN | Work delivered |
| --- | --- | ---: | ---: | ---: | ---: |
| CAD | Original | 2 | 0 | 38.38 | Incomplete |
| Grid center | 220 | 14 | 0 | 18.75 | 59.9% |
| Best short score of 75 | 440 | 13 | 0 | 12.92 | 66.0% |
| 120B first pick | 302 | 14 | 1 | 18.21 | 65.9% |
| 120B best of five | 301 | 13 | 1 | 13.41 | 69.7% |
| Editor with either start | 441 | 13 | 1 | 17.94 | 66.9% |

None of the 75 placements passed all 36 **short** tests. A larger grid of 759 placements also had zero passes across the short panel. The best count on that grid was 20 of 36. Geometry edits or changes to the operating specification are worth testing on a part where a placement search has no feasible answer.

To reproduce the trained cases, start from the [placement workspace and recordings](training.md#replay-the-proposals-on-a-cpu). The editor comparisons also use the trained small policy in `runs/editor`. Run the earlier beam controls, tandem experiment and shared LAMMPS build first. The [support runner](../scripts/beam_supports.py) replays the measured short history, deduplicates mounts, checks or runs the panel and then performs the two static support tests. Use `--stage check` to inspect just the selections.

```sh
out=artifacts/examples/placement
drive=examples/recordings/drive.json
nanollm design drive configs/beam.json "$out/model" --recorded "$drive" --budget 1
nanollm design drive configs/beam.json "$out/model-five" --recorded "$drive" --budget 5
nanollm design drive configs/beam.json "$out/model-editor" --recorded "$drive" --editor runs/editor
nanollm design drive configs/beam.json "$out/editor" --editor runs/editor
set -- "$out/model" "$out/model-five" "$out/model-editor" "$out/editor"
python scripts/beam_supports.py "$@" --workers 2
python scripts/beam_report.py --design "$@" --tandem .local/tandem --relax .local/relax-beam
```

## Viewing the motion

Run `python scripts/beam_view.py` after the beam report. The [offline viewer](../examples/beam/gears.html) embeds both atom sets, force peaks, phase extremes and gap minima. Each simulation contributes up to 512 time intervals, retaining interval starts and force maxima along with global extremes and the terminal state. The viewer interpolates the measured angles, applies rigid 3D rotations to the CAD sites, and renders with a depth buffer. Display radii and colors aid visibility. Simulation contact lengths are independent of the display.

The work trace reconstructs the exact dissipative substep from the recorded follower velocity and torque. The generator checks cumulative load work against the simulator before writing the file. Use the full traces for quantitative analysis. The display captures peaks but does not preserve their exact widths.

## Reshaping teeth

The [tooth study](../configs/tooth.json) asks two questions. Does changing the surfaces help when the mount is optimized too? Can policy-gradient self-play find better designs than sampling uniformly with the same simulation budget? These searches are separate from both the language model and the five-call editor. They run directly on the Moore assembly rotors. Use `python scripts/tooth_league.py all --workers 5` after building the simulator. Individual stages are `training`, `selection` and `evaluation`. The launcher checks the exact binary, source and experiment hashes on resumption.

### Edits

[Trace connected rows](../src/nanollm/gears/carve.py) of five or eight surface carbons within 8 Å of the outer radius. Each row begins and ends at a carbon with two carbon neighbors. Its interior consists of carbons with three carbon neighbors. All edited sites have four bonds including their hydrogens. Sort rows by position and direction on each tooth. Repeat each operation on every tooth to limit imbalance.

Remove the specified rows together with their hydrogens. Replace each broken carbon bond on the retained side with a 1.095 Å C–H bond along its old direction. Preserve all unchanged sites and every retained atom's original degree. Reject edits that disconnect the part, affect an unsuitable carbon, leave a new terminal carbon, cause two caps to converge, place a new H within 1.57 Å of another H or 1.8 Å of a nonparent carbon, or move the transverse center of mass by more than 0.05 Å. Verify the original bushing sites. A graph passing these checks can still be strained, chemically unstable or impossible to manufacture.

The stock part and 43 distinct edits remain on each rotor. The 17 spacings, 13 axial offsets and 16 registrations give 3,536 mount options. The combined language contains 6,845,696 programs. A code is a list of five values in order, giving the driver's edit, the follower's edit, spacing and offset in Å, and the register in teeth. The two leading zeros select the uncut rotors.

### Four equal budgets

Use two choices of action space (mount only, or mount and tooth edits) and two searches (uniform, or [league self-play](../src/nanollm/gears/league.py)). Each arm uses two seeds, 32 rounds per seed, 32 independent matches per round and two proposals per match. Each proposal faces nominal operation, a perturbed mount and a simultaneous duty and mount change. Both competitors see the same challenges. This yields 4,096 proposals and 12,288 short simulations per arm, including repetitions. Use the same uniform variates across arms. Repeated programs are ranked by their mean observed utility.

The learned policy has a separate categorical distribution for each design field. Features share information between nearby dimensions and edits containing the same row. A fixed 8% uniform mixture ensures every action stays available. Compare the two 25/25/50 utilities using the same signed margin rule as the language model. Apply likelihood gradients from both sides with opposite rewards, an entropy bonus and Adam ascent. The implementation differentiates the exploration mixture and its entropy. Uniform arms never receive a parameter update.

### Selection and independent measurement

1. Reevaluate each arm's top 64 distinct programs on 12 shared six-pitch cases. Reevaluate the top eight survivors on a different 12-case panel of 16 pitches. Select by 25% nominal utility, 25% mean and 50% worst case, breaking ties by program order.
2. Lock all four choices before the final panel. Report the same two edited mounts with the cuts removed, the original geometry, the middle grid placement and the best short-run program as controls.
3. Test 48 full revolutions per choice with previously reserved initial engagements and a separate seed for offsets and duty. Halve the time step on the first eight cases. Keep slips, collisions, engagement failures and failed accuracy checks in the denominator. Report the mean delivered fraction when accurate and an alternative giving failed cases zero credit.

Starting angles advance both gears by equal numbers of pitches with opposite signs. Search and selection use even starting indices on the eight-tooth driver. Final trials begin with odd ones. A full turn will visit every tooth. This is a holdout of operating conditions and initial engagement within one machine. It cannot establish transfer to another geometry. The tiny pipeline check used one pitch and a different test seed. The 48-case panel uses the seed in the published recipe.

Generate the paired report with `python scripts/tooth_report.py --exports trim_league trim_league_uncut mount_league trim_random`. This checks the fixed choices and measurements and exports an additional nominal run at starting tooth zero. The portable files in `artifacts/examples/tooth` use the [same format](synthesis.md#from-a-request-to-coordinates) as the language model's output. They retain the original assembly coordinates. Use the separate 48-condition panel for comparisons.

For pass fraction, completion, mean utility and unconditional delivery, resample matched conditions 4,096 times within three strata. Keep the single nominal condition fixed. Resample mount-only errors separately from simultaneous changes in duty and mounting. Report the central 90% interval. These intervals describe sensitivity to the particular challenge set. They exclude variation between independent fits and force-field bias. The worst-case-weighted score is reported directly.

### Measured tooth changes

The [locked tournament](../reports/teeth.json) used 49,152 training simulations, 3,072 qualifying simulations and 384 selection simulations. It compared nine fixed designs on 432 reserved trials. Another 72 trials repeated the first eight conditions at half the step.

| Design | Finished / 48 | Passed / 48 | Mean delivery when balanced | Mean delivery with failures at zero |
| --- | ---: | ---: | ---: | ---: |
| Original CAD | 9 | 0 | 37.0% | 0.0% |
| Uniform search, mounts | 29 | 7 | 74.4% | 11.5% |
| Self-play, mounts | 30 | 8 | 75.1% | 12.9% |
| Uniform search, cuts and mounts | 44 | 23 | 68.5% | 34.5% |
| Self-play, cuts and mounts | 38 | 25 | 78.7% | 42.0% |
| Same mount as the preceding row, both cuts removed | 30 | 1 | 74.7% | 1.6% |

The 15,136-atom self-play design uses driver edit **5** (diagonal−), follower edit **59** (both flanks plus upper and lower edges), spacing 80.5 Å, offset −6 Å and register 10. Restoring the original teeth at this placement loses 24 passes and gains none. The paired pass improvement is +50.0 percentage points, with a central 90% interval of +39.6 to +62.5 points. The placement-only self-play control also trails by 17 passes.

The comparison to uniform search over the same edits is less decisive. The paired interval for pass improvement is −8.3 to +16.7 points. For credited delivery it is −1.9 to +17.5 points. The uniform design finished six more runs. The data support an advantage for these tooth changes under this contact model. They leave the choice of optimizer open.

The [interactive comparison](../examples/assembly/search.html) uses a separate starting tooth and the portable challenge panel. The edited self-play design delivered 87.69% at 1.66 nN peak at the nominal 810 pN nm and 54 ps per pitch. The matched intact control delivered 72.87% at 10.96 nN. They passed 10 and zero of the 15 physical conditions, respectively. The mount-only policy passed six and uniform tooth search passed eight. These 15 conditions differ from the reserved 48 above.

```sh
set -- artifacts/examples/tooth/trim_league artifacts/examples/tooth/trim_league_uncut artifacts/examples/tooth/mount_league artifacts/examples/tooth/trim_random
nanollm challenge "$@"
nanollm view artifacts/tooth-search.html "$@" --labels "Self-play cuts" "Same mount intact" "Mount only" "Uniform cuts"
```

### Secondary integration checks

Halving the step changed five pass decisions in 72 comparisons. The selected edited self-play program retained all eight verdicts, while the mount-only self-play program changed two. After seeing this sensitivity, we kept every design and operating condition fixed and added [a follow-up](../configs/endurance.json).

```sh
python scripts/long_turns.py --workers 5
python scripts/endurance_report.py
```

Run the first command on the original compute host with its compiled kernels. Run all 48 trials per design at 0.005 ps and 0.0025 ps, requiring exact agreement on the repeated eight at 0.005 ps. At 0.005 ps also request 160 pitches. Abort on collision or slip as before. Count completed cycles, allowing for the half-pitch cold-start ramp in elapsed time. Verify that every early abort in the shorter run occurs at exactly the same step in the long run.

Report at each setting, plus the number of conditions passing all three one-turn resolutions and the ten-turn extension. Surviving a cycle means reaching its end without a stopping event. Other limits, including reaction and tracking, can still fail. These are repeat measurements of the original 48 scenarios. They do not increase the number of independent operating conditions.

The [1,296 follow-up trials](../reports/endurance.json) reused the 48 original cases. The counts below are passes. The last column is the intersection across all four settings.

| Design | 10 fs | 5 fs | 2.5 fs | Ten turns at 5 fs | All four |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform placement | 7 | 7 | 7 | 1 | 1 |
| League placement | 8 | 6 | 9 | 1 | 1 |
| Uniform tooth edits | 23 | 21 | 21 | 19 | 19 |
| League tooth edits | 25 | 25 | 25 | 24 | 24 |
| Uniform edits removed | 0 | 1 | 3 | 0 | 0 |
| League edits removed | 1 | 2 | 1 | 0 | 0 |
| Original | 0 | 0 | 0 | 0 | 0 |
| Centered | 0 | 0 | 0 | 0 | 0 |
| Best short simulation | 1 | 1 | 1 | 1 | 1 |

The league edits retained all 25 verdicts across the three one-turn measurements. One failure changed type. The largest absolute change in delivery between 5 and 2.5 fs was 4.32 percentage points where both runs balanced work. Of 48 cases, 34 finished ten turns. Of these, 24 passed all limits. Across all four settings the paired difference in pass fraction relative to intact teeth was +50.0 points, with a central 90% interval of +39.6 to +60.4. Against uniform tooth edits the difference was +10.4 points and the interval was −2.1 to +22.9. No inference about service life follows from ten simulated turns.

### Playing against operating conditions

The [follow-up game](../configs/mount-game.json) asks whether a designer can trade some nominal efficiency for tolerance to assembly errors. It reuses the 32 finalists above. For the top four of each arm, add four nearby placements by changing one coordinate at a time. Shift the spacing by ±0.125 Å or the offset by ±0.75 Å. Keep the cuts and registration fixed. There are 94 different machines after deduplication.

```sh
python scripts/mount_game.py develop --workers 4
python scripts/mount_game.py test --workers 4
python scripts/mount_report.py
```

An admissible machine earns its delivered fraction capped at one. All other outcomes earn zero. The designer chooses a probability distribution over machines. Simultaneously a challenger chooses a distribution over 12 groups of conditions. Each group crosses a signed load with one quadrant of spacing and axial errors. The score weights the nominal case by 15%, the uniform average over all stress cases by 50% and the challenger's choice of groups by 35%. The challenger sees the designer's distribution, never the particular machine sampled. A mixture means a fleet of fixed designs. It cannot switch gears in an individual trial.

- **Development** uses four cases per group at 18, 27, 36 and 54 ps per pitch, with loads of 810, 1,350 and −810 pN nm. Each group uses all four even starts and one cold start. Draw spacing errors up to 0.23 Å, axial errors up to 0.92 Å and contact scales within 1%. Add a nominal 810 pN nm, 54 ps per pitch measurement at start zero. Run 16 pitches at a 10 fs step.
- **Strategy** uses 4,096 steps of entropic mirror-prox. Compute both players' best response bounds and check against an independent linear program. Reject a gap above 0.005. Save the full distributions and the guarantee after keeping only the four most probable machines and renormalizing. Lock the most probable machine, the best single worst-case machine, the best by nominal delivery alone, the best by nominal plus uniform exposure, the four prior winners and the corresponding intact controls for both robust single-machine choices.
- **Evaluation** uses eight new cases per group with odd starts, fresh deviations and a 5 fs step. **Transfer** uses 540, 1,080 and −1,080 pN nm at 24 and 42 ps per pitch, four cases per group and the same finer step. Repeat the nominal trial at start five in both and require identical outcomes. Keep that trial fixed in paired resampling within the 12 groups. Apply the locked designer weights before taking the minimum over groups. A guarantee on development covers only that finite table.

This is a separate optimization of existing designs prompted by the earlier tournament. It has no language-model updates. Keep its results separate from the original comparison of search methods.

### Measured load game

The [locked game](../reports/mount-game.json) included 4,606 development trials. The independent game value was 0.38878. After 4,096 updates the upper and lower bounds differed by 0.000666. Limiting the fleet to four machines retained 90.96% of the probability mass and a development guarantee of 0.38605. A pure design guaranteed at most 0.36922. The largest challenger weight went to the group with both offsets positive at 1,350 pN nm.

The modal, best single robust and best average designs all used edits 5 and 59 at 80.5 Å, −6 Å, register 3. They are one physical observation. The earlier tooth league champion used register 10. Each stress column below excludes the nominal trial. Fleet rates average over the locked mixture of four machines.

| Strategy | Pass on 96 | Mean credit | Worst group | Pass on 48 transfer | Mean credit | Worst group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single robust choice | 21.9% | 0.167 | 0 | 20.8% | 0.149 | 0 |
| Same mount intact | 1.0% | 0.009 | 0 | 0% | 0 | 0 |
| League champion | 29.2% | 0.220 | 0 | 33.3% | 0.238 | 0 |
| Four-machine fleet | 30.7% | 0.232 | 0.129 | 29.0% | 0.205 | 0.048 |
| Second fleet member, exploratory | 43.8% | 0.328 | 0.171 | 39.6% | 0.272 | 0.145 |

The fleet improved pass fraction over the single robust choice by 8.8 percentage points on evaluation and 8.1 on transfer. The central 90% paired intervals were +5.8 to +11.9 and +4.5 to +12.0 points. The intervals against the earlier champion spanned zero in both cases. The fleet also sacrificed nominal delivery, from 88.4% to 82.7% in the game. The second member had the best observed worst-group credit on both panels. Its identification used those results.

### Fresh crossover study

The [new protocol](../configs/confirmation.json) fixes an exploratory candidate, called `mix1`, before running any new conditions. The 15,072-atom pair uses edits 28 and 59 at 79.75 Å, +6 Å, register 0. Compare with `trim_league` on a **primary endpoint of paired stress pass fraction**. Keep the other analyses descriptive. Include the uniform champion and the robust single choice. To separate placement from the change in driver teeth, test both sets of cuts at both installations and restore intact teeth at each. The follower edit is fixed except for the intact controls.

Use three fresh loads, 720, 1,170 and −900 pN nm, and four fresh periods, 21, 30, 39 and 48 ps per pitch. Each of 12 load and error-sign combinations has 16 stress tests. All eight initial teeth appear twice per group and one start per repeat of four is cold. Use the same 1% scale variation, 0.23 Å transverse and 0.92 Å axial error bounds as the preceding game. The separate nominal trial starts at tooth seven. Run the full 192-case comparison at 5 fs for 16 pitches. Rerun the first repeat of each group for four machines at 2.5 fs and for ten follower turns at 5 fs. Compare the same starts and errors. Take central 95% intervals over 8,192 paired resamples within groups. These measure variation over a finite stress panel under one contact model.

```sh
python scripts/confirm_design.py --workers 4
python scripts/confirmation_report.py
```

#### Confirmed results

The [1,936 simulations](../reports/confirmation.json) took 351,294,781 integration steps. At one follower turn the new pair passed **98 of 192**, against **59** for the previous league choice. It won 45 cases and lost six, a difference of 20.3 percentage points with a paired interval from +14.1 to +26.6. The uniform champion passed 49 and the single robust choice passed 55.

| Installation | Tip cuts | Diagonal cut | Intact |
| --- | ---: | ---: | ---: |
| 79.75 Å, +6 Å, 0 | 98 | 87 | 6 |
| 80.50 Å, −6 Å, 10 | 48 | 59 | 0 |

Placement matters. At the new installation the tip cuts gained 11 passes over the diagonal cut. At the earlier installation they lost 11. The sign of that difference depends on the mount. Averaging delivery with failures scored zero favors the new pair, 0.3542 against 0.2261. Restricting to the 53 cases both passed reverses the comparison. Total work delivered per unit of positive input work was 71.05% against 74.09%. The evidence supports greater coverage of the operating range.

| Matched rerun | New pair | Prior league | Uniform | New mount, intact |
| --- | ---: | ---: | ---: | ---: |
| One turn, 5 fs | 24/48 | 13/48 | 11/48 | 1/48 |
| One turn, 2.5 fs | 23/48 | 13/48 | 11/48 | 3/48 |
| Ten turns, 5 fs | 19/48 | 8/48 | 8/48 | 1/48 |

Reducing the step changed three new-pair decisions, with two losses and one gain. The ten-turn run lost five of its original 24 successes. The same 48 starts appear in all three rows. The errors, contact law and rigid-body assumptions are shared.

#### Inspect the geometry

The [six assemblies](../examples/assembly/crossover.html) share a portable 810 pN nm, 54 ps per pitch test. Each row uses one placement and each column one choice of teeth. Both edited drivers mesh with follower 59. The two intact versions retain both original rotors. Entries are passes on the same 15 conditions, separate from the randomized 192.

| Placement (span, offset, register) | Tip cuts | Diagonal cut | Intact |
| --- | ---: | ---: | ---: |
| 79.75 Å, +6 Å, 0 | 13 | 13 | 7 |
| 80.50 Å, −6 Å, 10 | 10 | 10 | 0 |

On this panel the gain in pass count follows the placement. This leaves a meaningful efficiency trade-off between the cuts. At the first placement the tip cuts deliver 72.6% in the nominal run and the diagonal cut delivers 66.3%. At the second those figures are 82.9% and 87.7%.

The tip-cut candidate at the first placement has [XYZ coordinates](../examples/assembly/candidate.xyz) in Å and a [V3000 connection table](../examples/assembly/candidate.mol) with 22,512 edges. The driver occupies the first 4,374 sites, the follower the next 10,698. The pair contains 10,560 carbons and 4,512 hydrogens, including 384 new caps. The file encodes CAD connectivity. Disable automatic hydrogen addition. There are 1,728 original carbons with three neighbors, and assigning chemical bond orders would require further analysis. These are initial coordinates of a rigid-body hypothesis.

```sh
python scripts/confirmation_examples.py
set -- artifacts/examples/crossover/mix1 artifacts/examples/crossover/prior_cuts_new_mount artifacts/examples/crossover/candidate_intact artifacts/examples/crossover/new_cuts_prior_mount artifacts/examples/crossover/trim_league artifacts/examples/crossover/prior_intact
nanollm challenge "$@" --workers 3
nanollm view artifacts/crossover.html "$@" --labels 'New mount · tips' 'New mount · diagonal' 'New mount · intact' 'Prior mount · tips' 'Prior mount · diagonal' 'Prior mount · intact'
```

### Where speed becomes limiting

Among the 192 matched stress cases the tip-cut pair at the new mount passed 0, 8, 43 and 47 of the 48 cases at 21, 30, 39 and 48 ps per pitch. The diagonal pair at the earlier placement passed 0, 5, 21 and 33. On the tip-cut pair, all 94 failures were collisions or violations of clearance or reaction limits. This prompted a separate game at higher speed. This gear family and the previous results inform the new search.

#### The complete surface-row library

The [larger library](../src/nanollm/gears/speed.py) considers every subset of the same ten rows on an S8 driver and S16 follower. Each number is a ten-bit mask. Bit positions zero through nine denote flank−, flank+, tip−, tip+, diagonal−, diagonal+, upper−, upper+, lower− and lower+. The original 44 programs use different numbers. For example, edits 28 and 59 correspond to masks 12 and 963. After the graph, cap and mass checks, 687 of the 1,024 masks on each rotor were rejected for their effect on core coordination. Another 150 reproduced a smaller mask's deleted sites and identical graph. The 187 distinct choices per rotor with 35 spacings, 57 offsets and 16 registrations define 1,116,210,480 possible programs. A program can still fail to engage.

Use `nanollm cuts S16 --all-rows --report artifacts/masks.json` for the accepted masks and their prior edit numbers where available. `nanollm carve artifacts/pair --rows 12 963 --span 79.75 --axial 6 --clock 0` exports the tip-cut design, simulates one turn of the follower and checks the coordinate and trajectory files. Defaults are 810 pN nm, 54 ps per pitch and a maximum step of 5 fs. Use `--pitch 30 --load -925` to reverse direction and increase speed, or `--dt 0.0025` to halve the maximum step. Span is 77.5–81.75 Å in 0.125 Å steps. Axial offset is −7 to +7 Å in 0.25 Å steps. Register is 0–15. A feasible cut can yield an unseated assembly. Always inspect `simulation.admissible` before interpreting its work.

The [single-rotor survey](../configs/speed.json) fixes the other rotor and the placement at the tip-cut candidate. This gives 373 distinct pairs. Cross four periods with three loads. Count every failure as zero delivered work in the average over 12 equally weighted conditions. Take the machine with highest mean credit, breaking ties in increasing program order. The 4,476 survey trials are separate from the policy training.

Of the 373 pairs, 61 passed no cases. Ten passed ten and none passed more. The highest average credit was 0.59557 with masks 588 and 963. The driver removes both tip rows, upper− and lower+. The starting pair at 12 and 963 scored 0.56901. Both passed ten. At 21 ps per pitch, the 588 driver averaged 0.68982 credit versus 0.20500, but it lost ground at both 27 and 33 ps. These are four-pitch measurements selected from the same development trials.

#### Learning which edit to make

Three [population searches](../configs/speed-search.json) start with the same 16 machines. The **expanded** and **standard** policies learn to choose among eleven mutations using the larger and original libraries respectively. The **fixed** arm keeps the mutation probabilities uniform on the larger library. Every arm retains winners. A policy chooses a kind of change, such as one row, a different mount or a crossover. It does not see future test outcomes. The geometry search uses a small categorical policy independent of the language model.

Each of 32 rounds pairs each incumbent with one challenger on the same eight stresses. Include four pitch times at each of two random loads, with two cold starts, four even-numbered starting teeth and fresh contact and placement errors. Utility contributes 5% times one plus the original utility, a pass contributes 35%, and delivery on a pass contributes up to 55%. Combine 80% mean with 20% worst speed average. Replace only on a strict win. Learn from [antisymmetric match rewards](../src/nanollm/gears/league.py) using a likelihood gradient, 20% uniform exploration and an entropy bonus. Each arm plays 512 matches requiring 8,192 four-pitch trials.

Qualify the surviving designs and fill to 48 distinct entries in descending order of mean score across all visits. Test 24 eight-pitch cases and a nominal case, then test the best eight on 36 full-cycle cases and one nominal. A failed nominal run ranks below a passed nominal run. This gives 1,496 additional simulations per arm. Freeze one champion per arm. With one training seed the result measures these particular machines. It cannot identify the best optimizer across seeds.

#### Independent speed comparison

The [prospective protocol](../configs/speed-test.json) fixes the primary comparison between the expanded champion and the preceding tip-cut candidate on **240 cases at 21–33 ps per pitch**. The full set of 384 crosses eight pitch times and three new loads with 16 starts. Each group sees each tooth twice. Four starts per group begin at rest. The same perturbations apply to every contender. Include the standard and fixed winners, the one-rotor survey winner, the old league design and three controls. The controls use intact teeth on the expanded placement and both crosses between the expanded and tip-cut machines. Evaluate identical programs once.

Use a 5 fs step for one follower turn. Repeat four starts per group at 2.5 fs and two per group for ten follower turns at 5 fs on four machines. Report work over common successful cases separately from pass fraction and unconditional delivery. Draw 8,192 paired resamples within speed and load groups. Interpret secondary contrasts descriptively.

```sh
python scripts/speed_survey.py --workers 4
python scripts/speed_search.py --workers 4
python scripts/speed_holdout.py --workers 6
python scripts/speed_report.py
```

Use `--verify` on each command to replay the proposal and selection logic, check the saved trajectories' operating points and recompute the work balance from stored measurements. A replay checks measurements without rerunning the integrator.

#### Results at higher speed

[Compare the speed trials](../examples/assembly/speed.html) · [Read all paired estimates](../reports/speed.json)

The expanded-library winner passed **65 of 240** primary cases. The earlier tip-cut design passed **37**. On 44 cases only the expanded design passed and on 16 only the earlier one did. The gain was 11.7 percentage points with a paired 95% interval of +6.3 to +17.2. Averaging delivery with failures set to zero gave 0.1665 versus 0.1053. On the 21 cases both passed, total load work divided by total positive input plus drawdown was **62.60% versus 69.74%**. The gain in operating coverage came at a cost on those common successes.

| Winner or control | Driver and follower masks | Span, axial offset, register | Fast passes / 240 | All / 384 | Half step / 96 | Ten turns / 48 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Expanded | 64, 963 | 80.00, −5.25, 0 | 65 | 202 | 46 | 16 |
| Standard | 0, 963 | 80.375, +5.75, 6 | 57 | 195 | 46 | 14 |
| Uniform mutations | 0, 963 | 80.375, +6.75, 2 | 70 | 209 | 53 | 17 |
| Earlier tip cut | 12, 963 | 79.75, +6.00, 0 | 37 | 161 | 42 | 14 |
| Earlier diagonal | 16, 963 | 80.50, −6.00, 10 | 20 | 99 | — | — |
| Single-rotor survey | 588, 963 | 79.75, +6.00, 0 | 22 | 116 | — | — |
| Uncut on new mount | 0, 0 | 80.00, −5.25, 0 | 0 | 2 | — | — |
| Tip cuts on new mount | 12, 963 | 80.00, −5.25, 0 | 13 | 88 | — | — |
| New cuts on earlier mount | 64, 963 | 79.75, +6.00, 0 | 28 | 114 | — | — |

The two distances use Å. Each of the nine machines ran the full panel. Four also ran the repeat panels. The 4,032 stress tests and 17 nominal controls give 4,049 new integrations. Swapping just the cut or just the mount into the earlier machine lowered its pass count. They work best as a pair. Uniform mutations produced the best count of these three searches. The expanded policy trailed it by 2.1 points on the primary cases with an interval from −7.9 to +3.3. This experiment establishes no advantage for learning mutation probabilities over keeping them uniform.

| Time per pitch, ps | 21 | 24 | 27 | 30 | 33 | 36 | 39 | 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanded passes / 48 | 0 | 2 | 7 | 24 | 32 | 43 | 46 | 48 |
| Earlier tip cut / 48 | 1 | 0 | 2 | 10 | 24 | 34 | 42 | 48 |
| Uniform mutations / 48 | 0 | 0 | 9 | 18 | 43 | 43 | 48 | 48 |

At 21–33 ps, the expanded machine had 39 collisions, 104 completed runs violating both support and clearance limits, 30 missing only the clearance target and two missing only the support target. Reducing the integration step to 2.5 fs changed 1 of its 96 repeated decisions. On the 48 longer tests the number of passes fell from 23 at one follower turn to 16 at ten turns. The result still depends on the observation window.

#### Repeat a particular case

Use the case number shown in the speed trials. All panels use the original numbers. The smaller panels accept just their sampled IDs. A custom exported machine must have an eight-tooth driver and sixteen-tooth follower and match the single-track mounting convention. In this example the exported geometry and the catalog choice should give the same result.

```sh
nanollm carve artifacts/upper --rows 64 963 --span 80 --axial -5.25 --clock 0
python scripts/stress_case.py --case 161 --designs expanded anchor --pairs artifacts/upper
python scripts/stress_case.py --stage refine --case 4 --designs expanded fixed
```

For case 161 at 30 ps and +1,250 pN nm the catalog and exported machines both passed. Repeating the Spark integration on a Mac gave the same 6.5783 nN peak and 0.64826 work fraction. The earlier design passed with a 7.1587 nN peak and 0.74433 fraction. Agreement for this deterministic trajectory is a numerical check on export and playback. It gives no independent evidence for the physical force law.

## Letting the input speed change

With a prescribed input speed, the motor supplies whatever torque is required to hold it. The [constant-torque panel](torque.md) lets both shafts respond to contact forces. It compares stationary and moving starts under the same motor torque and retains the prescribed control for the same installations.

## Passive shaft motion

[The movable-shaft study](radial.md) lets the follower slide away from the driver and return against a spring. It counts load work and support heat separately. The paired comparisons use the same fixed-rate cases as the motor tests.

## A changing load

All preceding rigid tests seat the follower under one load and then let it move. Does a successful installation survive a change of load while turning? Use a pair directory created by `nanollm synthesize`, `optimize` or `carve`. After the [earlier example](#repeat-a-particular-case) try

```sh
nanollm duty artifacts/upper --pitch 54 --loads -810 -405 -1215 -810 --start 3 \
  --dt 0.01 --report artifacts/load.json --trace artifacts/load.npz
```

Each number is the resisting torque in pN nm at the ideal output speed for **one driver turn**. Its sign selects the direction. All signs must agree. The driver has constant speed. The follower starts at the target speed and the usual equilibrium angle for the first load. Each subsequent step in load changes only the viscous coefficient. Its instantaneous torque remains proportional to the *actual* follower speed. Keep the final angle, angular velocity and accumulated work at every boundary. There is no fresh seating or velocity reset. Each turn and the entire run must clear the mechanical limits and work checks to earn credit.

The [continuation code](../src/nanollm/gears/duty.py) reuses the same native integrator over complete driver revolutions. It checks all eleven trajectory columns at every boundary and reconciles total work with the turn sums. `--trace` saves the complete trajectory with its column names. A machine that never seats has no trajectory. Positive input work counts only the positive part of the motor power. The denominator for the whole run adds any net depletion of stored energy once.

We checked the restart against uninterrupted three-turn trajectories in both directions on the expanded machine at 54 ps and 810 pN nm. The delivery fraction changed by less than 10⁻¹². In the example above the four turns passed with a total fraction of 0.64214 and work error of 3.5 × 10⁻⁷. A free flywheel test independently checks exponential decay and dissipated energy after a change of drag.

### Prospective comparison

The [schedule](../configs/duty.json) fixes three periods and both directions. Give every starting tooth fresh errors up to 0.23 Å in spacing, 0.92 Å in axial position and 1% in contact scale. This yields 48 installations. Test three four-turn profiles per installation. Each has the same average load setting of 900 pN nm. The steady profile never changes. The two stepped profiles have middle turns at 450 and 1,350 pN nm, in opposite orders. Repeat two of the eight starts in each speed and direction group at half the original 5 fs step.

For the [fixed S8–S16 request](../examples/briefs/assembly.json), compare the supervised or self-play policy chosen on validation with a uniform start. Both use four search rounds, complete-cycle qualification, seed 347 and 131 simulator calls. The primary quantity is the difference in delivered fraction with failures at zero, averaged first over the two pulse orders at each installation. Take 8,192 paired resamples of installations within speed and direction, keeping the two orders together. This measures sensitivity to perturbations of **two specific machines**. It cannot estimate an optimizer effect over unseen requests or training seeds.

Also check the direct proposal, its best of eight and four fixed beam controls from the speed search. The beam and standalone gears have different source coordinates and different search budgets. Report them separately. The existing single-load experiments motivated the study. Freeze the simulations, starting policies and scoring rules before observing the changing-load comparison.

### Reproducing the load study

Use one native build for the entire comparison. Start with the two [standalone searches](synthesis.md) and the direct and best-of-eight proposals in `artifacts/examples/{model-full,uniform-full,learned,learned-eight}`. The other four choices come from the pinned speed report.

```sh
python scripts/load_study.py --workers 4
python scripts/load_study.py --verify
python scripts/load_report.py
python scripts/load_report.py --verify
```

Work is resumable by design, installation and time step. Each file contains the three load orders so the first full turn can be compared exactly. The report checks the actual work, change of stored energy, phase, speed ratio, load, common support limit and continuity of every turn. It recomputes pass decisions on the four turns and their union. The released `load_steps` table includes the failed starts. A failed start has no integrated trajectory. A slip or collision has the partial final turn and any earlier complete turns. Numerical repeats stay separate from primary trials.

### Load results

[Across 1,440 trajectories](../reports/duty.json) the two searches each passed **0 of 96** stepped tests. Of those failures, 82 for the model start and 76 for uniform occurred on the first turn, **before the load changed**. The integrator reached the end in 69 and 58 cases respectively, so completing a trajectory alone is a poor success criterion. Both searches earned zero credit in every resample. There are no common passes for comparing efficiency.

| Fixed design | Steady /48 | Light first /48 | Heavy first /48 | Stepped credit | Delivery on stepped passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standalone, model search | 0 | 0 | 0 | 0 | — |
| Standalone, uniform search | 2 | 0 | 0 | 0 | — |
| Standalone, first or best of eight | 0 | 0 | 0 | 0 | — |
| Beam, expanded edits | 39 | 36 | 32 | 0.4511 | 0.6368 |
| Beam, fixed edits | 42 | 35 | 38 | 0.5295 | 0.6964 |
| Beam, anchor | 37 | 25 | 24 | 0.3654 | 0.7159 |
| Beam, intact | 0 | 0 | 0 | 0 | — |

The separate beam controls show that the profiles are feasible. The fixed edits have the highest average credit even though the anchor delivers a larger fraction on its successful runs. Halving the step changed 3, 3 and 4 decisions in 36 checks for the expanded, fixed and anchor controls respectively. The largest discontinuity at a turn boundary used 0.59% of the numerical tolerance. The integrators took a total of 373,405,346 steps across 4,807 turns started.

## Bushing boundary sensitivity

Run `python scripts/support_check.py cad original 220 440` once the corresponding FIRE checks exist. This independent repeat uses the same starting coordinates, potential, solver limits and reaction measurements. It holds the outermost 4 Å at each end of each rotor's bushing assembly. The resulting 438 fixed sites leave 1,386 additional bushing atoms free to move. Track any interface H–C distance within 1.8 Å that is absent from the CAD bond list. Compare rim and interface displacements separately. All local dump IDs use one-based indexing with the driver first.

The interface is within the follower. It affects the internal relaxation, and is distinct from a collision between the two rotors. The contact simulator evaluates only cross-rotor forces. Even a converged static relaxation would leave thermal motion and long-term fatigue open.

### Static force convergence

The two short H–C distances in the original follower are near the 1.30 Å start of the C–H switching interval in the pinned potential. [Scan each hydrogen separately](../scripts/verify_bushing.py) along its line to the nearby bushing carbon. Freeze every other atom and compare the projected force to the negative central energy derivative at the measured coordinate and at 1.30 Å. The smallest difference length is 0.00001 Å. Use the original CAD bond lists to distinguish these pairs from the hydrogen's bonded parent.

Use the measured stiffness to change the displacement coordinates of the minimizer. The [preconditioner](../src/nanollm/gears/stationary.py) uses an isotropic spring of 12 eV/Å² on each original bond, 0.02 eV/Å² on the diagonal and 4,200 eV/Å² along each extra H–C contact shorter than 1.4 Å. Delete clamped coordinates and factor this positive matrix. Apply the inverse triangular factor to steps and its transpose to gradients. Check both transforms against the matrix. The springs define only the coordinates of the search. LAMMPS computes every energy and gradient with the same AIREBO potential.

```sh
sh scripts/shared-lammps.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/verify_bushing.py cad original 220 440
python scripts/settle.py whole cad original 220 440
python scripts/settle.py ends cad original 220 440
python scripts/anchor_report.py
```

L-BFGS starts from the CG output. The test for convergence uses the norm in Cartesian space over all mobile sites. Recalculate temperature-zero forces in an independent process with the original executable. Verify clamp positions, energy, residual, per-site forces and load reaction. Report the angle about each shaft acquired by the rim, the best-fit translation, remaining distortion and any CAD edges extending beyond the C–C or C–H outer cutoff. These length checks cannot determine bond order.

Each pose is allowed to relax independently. In particular a result can relieve peak forces by twisting the rotor out of its original contact configuration. Comparing reactions at these selected poses diagnoses sensitivity to compliance. There is no externally imposed follower torque in the minimization. This experiment cannot show a transmission maintaining its load through a turn.

### Relaxed reactions

All eight [static relaxations](../reports/supports.json) reached a free force norm below 0.01 eV/Å. An independent invocation of LAMMPS reproduced every final force component within 2 × 10⁻⁹ eV/Å. Every original C–C and C–H edge remained inside the outer length cutoff.

| Frame | Initial reaction, nN | Whole bushings fixed, nN | Outer ends fixed, nN |
| --- | ---: | ---: | ---: |
| CAD rest pose | 1.109 | 0.431 | 0.411 |
| Original at peak | 37.482 | 0.965 | 0.954 |
| 220 at peak | 18.749 | 0.564 | 0.543 |
| 440 at peak | 12.917 | 0.325 | 0.381 |

These are four separately selected starting poses. The reaction order at the three peaks survives both support choices. The magnitude is very sensitive to internal relaxation. With only the outer ends clamped, the driven rim rotated by 0.82° as the original assembly settled. A freely relaxed contact can release strain that still matters during an impact.

### Do the model's choices relax the same way?

The [extended measurements](../reports/learned-supports.json) add the three [model and editor placements](#long-runs-and-additional-designs) at their nominal peak poses. They used the same temperature-zero AIREBO relaxation. All six runs reached a residual mobile force norm below 0.00968 eV/Å. Recomputing the forces in another process changed no Cartesian component by more than 9.3 × 10⁻¹⁰ eV/Å.

| Mount | Initial reaction, nN | Whole bushings fixed, nN | Outer ends fixed, nN |
| --- | ---: | ---: | ---: |
| 302, first proposal | 18.209 | 0.300 | 0.268 |
| 301, best of five | 13.414 | 0.419 | 0.586 |
| 441, editor | 17.940 | 1.022 | 0.730 |

Among the six peak poses, 302 rose from fourth to first in order of least reaction under both support choices. At 302 with only the ends held, the driver rotated 0.86° during relaxation. Internal distortion, translation and rotation redistribute the forces. A relaxed pose does not measure delivered work or running clearance. The earlier moving panel still found only one passing case per placement.

After replaying the recorded placement and editor proposals, run the original controls above, then

```sh
python scripts/beam_supports.py artifacts/examples/placement/{model,model-five,model-editor,editor}
python scripts/anchor_report.py --poses cad original 220 440 302 301 441 --report reports/learned-supports.json
```

## Short flexible transmission test

The [worked pair](synthesis.md#worked-manual-example) gives a specific failure to investigate. In the uncut control, the highest rigid-body reaction occurred at 781.13 ps. Examine both machines on the **same 777 to 783 ps interval**. This selection deliberately targets one high-force contact. It is a numerical stress check and cannot estimate a population failure rate.

The [initialization](../src/nanollm/gears/segment.py) recovers the library order of the two CAD rotors, maps the retained sites through the two tooth edits and checks that all bushing sites are unchanged. Freeze just the outer 4 Å of each bushing. Use the measured input and output angles at 777 ps and minimize all mobile coordinates, including new hydrogen caps, with AIREBO. Require the free force norm below 0.01 eV/Å and check original edge lengths. This treatment lets the rest of the part twist and releases internal strain, so the initial structure can differ from a continuation of an 800 ps mobile-atom run.

At the beginning of the local segment add the recorded angular velocities to every mobile atom about its own shaft. The [integrator](../src/nanollm/gears/flexible.py) continues to rotate the driver's two end slabs together at the prescribed input speed. The follower's two end slabs share one free angle with the moment of inertia of just those atoms. A viscous load acts on that coordinate. The other atoms integrate independently in three dimensions with AIREBO forces. The follower receives angular impulses from the moments of the forces on its two ends. Damping removes kinetic energy analytically between two half drifts. The damping coefficient uses the same nominal speed and signed load as the rigid model. The energy balance includes the mobile sites, both output slabs, the prescribed drive work and the viscous energy loss.

Measure the net interaction force by summing all forces on the follower. Report forces on the held sites separately, as these include internal vibrations. Measure the signed drive work by integrating the opposite torque at the driver ends. The prescribed boundary carries constant kinetic energy. Keep the absolute numerical energy residual, kinetic temperature after subtracting the best rigid angular velocity of each mobile group, twists of both assemblies, transmission error and work. In a thermal system the net change in internal energy can dominate a short interval. Do not infer efficiency from this check.

The [fixed conditions](../configs/segment.json) compare starts at the relaxed minimum with 0.1 and 0.05 fs steps. Two additional starts use a 300 K classical Langevin bath on mobile sites for 1 ps with a friction coefficient of 10/ps and both supports at rest. Each seed assigns the same normal variates by source site across the two assemblies. New caps use separate slots. Remove the bath before applying rotation. Keep thermal velocities and positions. These preparations do not establish thermodynamic equilibrium or represent quantum vibrational populations.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/prepare_segment.py artifacts/examples/manual artifacts/examples/manual-uncut --start 777
python scripts/flexible_segment.py manual zero half warm-a warm-b
python scripts/flexible_segment.py manual-uncut zero half warm-a warm-b
```

Each run saves full coordinates, velocities, forces and the thermal generator state every 0.1 ps. Restart uses the same command. Scalar output is sampled every integration step. Checks cover work in an isolated damped coordinate, energy convergence on halving the step, off-center moments of force, correspondence between retained atomic sites and restoration from a partial calculation.

### Replay, diagnostics and data

After all four plans finish on both machines run `python scripts/segment_report.py` on the originating host. The [audit](../src/nanollm/gears/segment_audit.py) reconstructs the starting state and reads the full checkpoint chain. It evaluates AIREBO energy and forces at every saved configuration in a new LAMMPS instance. It checks the constrained positions, all accumulated work, analytic load decay, output angular velocity and angle against the scalar history. The total force check includes all sites. Clamp forces exclude the ideal external forces enforcing motion.

For the first driven sample after heating, verify that coordinates and velocities match the preceding terminal bath state exactly, then check the independently computed forces and energy against that checkpoint to 10⁻⁸ eV/Å and 10⁻⁸ eV. Use the stored terminal force array to reconstruct that starting row. Rebuilding a neighbor list can alter the order of floating-point sums. Every saved scalar in the resulting history must still match the original trace exactly, including that first row. Record the maximum initial force difference separately.

The net contact is the magnitude of the sum of forces over **all** follower sites. Compare its instantaneous maximum and the largest mean magnitude in any sliding 0.1 ps interval. The integral of this magnitude differs from the magnitude of the net impulse if the direction changes. The separate support force is the magnitude of the total on the constrained follower sites alone. Internal forces need not cancel within that subset.

The relative phase error starts at zero for each segment. It is the sum of signed input and output travel in units of their respective tooth pitches. A positive or negative final travel of the follower must be interpreted with the incoming speed and time window. The paired rigid comparison uses that same 6 ps crop. The flexible starts have been independently relaxed, which changes the contact position and internal energy.

For convergence compare the unheated 0.1 fs and 0.05 fs traces at common times, keeping the finer result as the reference. For thermal sensitivity keep the two warm trials separate. The short heating run does not establish a steady state. Apart from force and work histories, distances, edge lengths and twist are sampled only at the saved frames. Rim twist measures the change in best mass-weighted rotation about the support axis, excluding the bushings, relative to support motion. It starts from the first frame of each stage.

Use `--plans zero --blocks 7 --dest .local/mobile-pilot --report .local/mobile-pilot.json` to inspect only the first 0.7 ps. Such partial runs cannot enter a release. The [four optional dataset configurations](../cards/atompile.md#optional-flexible-motion) retain the provenance and enough physical detail to repeat the analysis.

### What the manual edit changed

The [replayed trajectories](../reports/flexible.json) cover 777–783 ps of the original pair. The driver advances 5.4°, so an ideal follower would turn −2.7°. Each pair carries its own rigid incoming velocity into the flexible run. Both start in the wrong direction. The intact follower starts at +0.00861 radians/ps versus +0.00109 for the edited one. The two experiments therefore include different amounts of incoming momentum as well as different surfaces.

| Preparation | Edited peak, nN | Intact peak, nN | Edited travel | Intact travel |
| --- | ---: | ---: | ---: | ---: |
| Rigid control | 5.977 | 28.306 | −2.917° | −1.196° |
| Mobile, unheated, 0.1 fs | 1.218 | 1.648 | −0.276° | +2.700° |
| Mobile, unheated, 0.05 fs | 1.218 | 1.648 | −0.276° | +2.700° |
| 300 K, seed 8371 | 2.851 | 3.577 | −0.753° | +2.944° |
| 300 K, seed 1979 | 4.257 | 6.487 | −0.884° | +2.517° |

Halving the time step changed the unheated follower angle by at most 3.2 × 10⁻⁶ radians. The large rigid peak contrast narrowed with flexible atoms. The manual design had a lower peak on both heated comparisons, including after averaging over 0.1 ps. The largest such averages were 1.866 versus 2.439 nN and 2.388 versus 4.529 nN. Neither pair tracked the target during these six picoseconds.

Each heated run had two bushing C–C edges beyond the 2.0 Å cutoff. The largest absolute work residual across the four runs was 0.714 eV. These trials show the local response of those prepared structures. They leave transport through a full rotation unresolved. All 532 saved frames and 640,012 scalar rows passed replay, including the switch out of the bath.

### Flexible check on the selected machine

The [second study](../configs/segment-search.json) concerns the actual winning cut pattern from the fixed tournament. Use the same mount for the edited machine and the original teeth. The uncut run peaked at 694.75 ps. Use 691 to 697 ps of each trajectory, with the same support masks and four integration conditions as in the manual example. This is a second deliberately selected stress interval. It does not represent a random sample of transmission service.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for machine in trim_league trim_league_uncut
do
  python scripts/gentle_start.py "artifacts/examples/tooth/$machine" --start 691
  python scripts/flexible_segment.py "$machine" zero half warm-a warm-b --config configs/segment-search.json --source artifacts/examples/tooth --dest runs/impact-staged
done
python scripts/segment_report.py --config configs/segment-search.json --source artifacts/examples/tooth --root runs/impact-staged --dest artifacts/atompile/mobile-search --report reports/flexible-search.json
```

The terminal reaction is computed on all follower atoms. A ring can have a large support reaction from its own vibrations even in the absence of inter-rotor force. Compare the maxima, time averages, absolute work residual and elapsed angle before attributing a difference to delivery.

The [verified mobile study](../reports/flexible-search.json) contains 532 saved configurations and 640,012 scalar observations including stage starts. Here are maximum net contact and signed output travel over the same 6 ps interval, using the driver’s positive direction as the sign convention.

| Test | Edited peak, nN | Intact peak, nN | Edited travel | Intact travel |
| --- | ---: | ---: | ---: | ---: |
| Rigid control | 0.330 | 10.962 | −3.067° | −2.538° |
| Mobile, unheated, 0.1 fs | 0.214 | 0.268 | −2.230° | +0.398° |
| Mobile, unheated, 0.05 fs | 0.214 | 0.268 | −2.230° | +0.398° |
| 300 K, seed 8371 | 0.605 | 1.627 | −2.938° | −0.148° |
| 300 K, seed 1979 | 1.479 | 2.539 | −2.572° | +0.261° |

Allowing the atoms to move almost eliminated the unheated peak-force contrast. The intact follower briefly went the wrong way. After heating, both edited runs had lower maximum and mean contact force than their matched controls. Two original bushing C–C edges in **each** machine were already beyond 2.0 Å by the end of heating with either seed. The heated driven histories have maximum absolute work residuals of 0.415–0.936 eV. Their angular response and force peaks motivate a different preparation. These intervals cannot establish energy efficiency. The input did negative net work over this interval in all eight mobile trajectories.

### Sensitivity to the path of relaxation

Direct preparation from both CAD poses at 691 ps reached the force criterion but left the follower's original C–H edge 5632–15558 outside its 1.8 Å cutoff. These are zero-based source indices after concatenating the S8 and S16 library parts. The edge runs between two original rim sites. Its hydrogen sits close to bushing carbon 5373 at the start. The direct optimizer finished with a 4.44 Å separation on the edited pair and 3.79 Å on the intact control. All repeats at 690 and 692 ps and both repeats at 691 ps on the other machine lost the same edge. This is a static minimization result. The original direct preparations were ineligible for dynamics.

The [second preparation](../src/nanollm/gears/descent.py) starts from the same 691 ps CAD poses. Take 24 descent steps in the spring metric. Cap each atom's move at 0.02 Å per step and halve the step until the Armijo decrease condition holds. Rebuild the metric at the new point. Then use the original unconstrained L-BFGS procedure on all mobile coordinates. The potential, mounting sites and tolerances stay fixed. Preserve all original edges as a check after minimization. There is no extra energy term for them.

The edited and intact controls ended **1.273 and 1.277 eV lower**, respectively, than their own direct results. Both cleared the force and edge checks. These states enabled the follow-up motion study. Neither path establishes a unique minimum. Use the [twelve-run replay](../reports/impact.json) to check these claims. An independent executable recomputed every force component within 1.3 × 10⁻⁹ eV/Å of the originals.

To reproduce the eight failed starts, invoke `scripts/prepare_segment.py` for each pair separately. Each writes its receipt and exits with failure. On the Spark use `--start 691 --dest runs/impact` and repeat at 690 and 692 with `runs/impact-690` and `runs/impact-692`. Use `--start 691 --dest runs/impact-mac` on the Mac. Gather the preparations alongside `runs/impact-staged` and `runs/impact-open`, then run `python scripts/impact_check.py` on the Mac. Each producer uses exact fixed coordinates. When independently reconstructing a pose, the audit permits a maximum difference of 10⁻¹¹ Å across platforms.

### Separating the contacts before heating

Both thermal trials with seed 8371 in the search study showed original C–C edges exceeding their 2.0 Å cutoff during initial heating. The same bushing sites were near the two short H–C contacts in the relaxed structure. The following study was motivated by that observation.

Find all H–C pairs in the starting geometry closer than 1.8 Å and absent from the original bond graph. Both machines had the same eight. Two of the eight were below 1.4 Å. The [opening procedure](../src/nanollm/gears/interface.py) operates on atoms within five bonds of these pairs, holding the outer shell and all support sites fixed. Move the pairs toward 2.0 Å in 12 steps. Minimize each step's length in a metric penalizing changes in the original bond lengths. Recompute the metric after every step. Check the whole assembly for overlaps. A 2.1 Å target brought a new non-parent pair inside 1.8 Å. At 2.0 Å none remained, and the maximum change to any original bond was 0.0061 Å. These targets were screened on the initial geometry alone.

Remove the temporary distance targets entirely. Use the same damped approach and free minimization. The two closest H–bushing contacts ended near 2.18 Å in both designs. The new local minima lay **1.73 eV below** the previous damped solutions for each machine. All original sites and edges remain present. This is a change in initial coordinates. The original optimization did not learn it.

```sh
for machine in trim_league trim_league_uncut
do
  python scripts/open_contacts.py "$machine"
  python scripts/flexible_segment.py "$machine" warm-a warm-b --config configs/segment-open.json --source artifacts/examples/tooth --dest runs/impact-open
done
python scripts/segment_report.py --config configs/segment-open.json --source artifacts/examples/tooth --root runs/impact-open --dest artifacts/atompile/mobile-open --report reports/flexible-open.json
```

Use the same seeds, thermostat settings, fixed boundaries, incoming rotation, drive and load as in `search`. The original site index fixes the noise for each retained atom. The experiment is conditional on the observed failure in seed 8371. Keep seed 1979 separate. A snapshot at 0.1 ps intervals can miss a short excursion. The reported extended edges are geometric flags. They do not resolve bond order.

In [the second warm comparison](../reports/flexible-open.json), **no original edge exceeded its cutoff at any saved frame** in either machine, during heating or during motion. Maximum absolute work residuals during motion fell to 0.011–0.020 eV. Peak net contact still favored the edited rotor, with a smaller contrast than before opening the bushing contacts.

| Seed | Peak contact, edited vs intact | Mean contact, edited vs intact | Travel, edited vs intact |
| --- | ---: | ---: | ---: |
| 8371 | 0.966 vs 1.195 nN | 0.160 vs 0.210 nN | −2.756° vs +0.018° |
| 1979 | 1.295 vs 1.694 nN | 0.181 vs 0.216 nN | −2.586° vs +0.202° |

The edited follower moved in the intended direction in both seeds while the intact follower had small net travel in the opposite direction. The support itself saw peaks of 39–49 nN. These include vibration within the rotor. As before, the input did negative net work during the sampled interval.

The [contact experiment](contacts.md) compares both preparations with independent electronic forces on extracted fragments. The matching [XYZ files](../examples/contacts) preserve the original positions of 32 native sites per fragment.

### The tip cuts under flexible motion

[Screen both pairs](../scripts/speed_window.py) at 810 pN nm, register zero and 5 fs steps. Use the same mounting, 79.75 Å spacing and +6 Å offset, and the same tooth. Include the ends of the intact trajectories even when a collision terminated a run.

| ps per pitch | Tip cuts, full turn | Intact, stopping time | Peak reaction, edited / intact |
| ---: | --- | --- | ---: |
| 39 | Pass, 624 ps | Collision at 339.085 ps | 5.16 / 22.10 nN |
| 42 | Pass, 672 ps | Collision at 411.280 ps | 5.10 / 22.75 nN |
| 48 | Pass, 768 ps | Collision at 424.285 ps | 5.32 / 25.16 nN |
| 54 | Pass, 864 ps | Pass, 864 ps | 3.81 / 4.63 nN |

For the primary flexible comparison take the first balanced common turn in that order. The intact control peaks at 703.725 ps. The window runs from 701 to 707 ps. Also [check the final six ps](../scripts/collision_window.py) at the fastest setting that reached at least six ps before an intact collision. That gives a second interval from 333.085 to 339.085 ps. The end is the last recorded rigid frame. The faster comparison was added after seeing the three collisions.

For both studies, open the same eight bushing contacts, remove the temporary constraints, and minimize. Require the norm of mobile forces below 0.01 eV/Å and all original edges within cutoff. Use new seeds 22613 and 41337 for the two 1 ps heating stages at 300 K. Drive 6 ps without a thermostat at 0.1 fs. Use the original entering angular speeds. Both pairs start afresh in each interval.

```sh
python scripts/speed_window.py
python scripts/collision_window.py
for study in fast collision
do
  if [ "$study" = fast ]
  then
    interval=selected
    pitch=54
  else
    interval=collision
    pitch=39
  fi
  config=artifacts/examples/window/$interval.json
  source_dir=artifacts/examples/window/$pitch
  output=runs/impact-$study
  for pair in tips intact
  do
    python scripts/open_contacts.py "$pair" --config "$config" --source "$source_dir" --dest "$output"
    python scripts/flexible_segment.py "$pair" warm-a warm-b --config "$config" --source "$source_dir" --dest "$output"
  done
  python scripts/segment_report.py --config "$config" --source "$source_dir" --root "$output" --dest "artifacts/atompile/mobile-$study" --report "reports/flexible-$study.json"
done
```

### Did the rigid collision survive?

Each interval has 280,000 integration steps. Independent replay verified 288 saved frames per interval. No tracked original edge exceeded its cutoff at any saved frame, including during the baths. The maximum absolute driven work residual over all eight trajectories was 0.02085 eV.

The following measurements compare the two machines at the same elapsed time. Peak is the maximum instantaneous magnitude of net contact. The next two columns show the largest mean magnitude over a moving 0.1 ps interval. Travel is signed output angle.

| ps/pitch and preparation | Peak, tips (nN) | Peak, intact | Mean peak, tips (nN) | Mean peak, intact | Tips travel | Intact travel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 54, rigid | 2.193 | 4.630 | 2.191 | 4.623 | −2.485° | −2.985° |
| 54, seed 22613 | 2.271 | 3.605 | 1.080 | 2.747 | −0.994° | −1.152° |
| 54, seed 41337 | 2.774 | 3.332 | 1.499 | 2.060 | −1.284° | −1.454° |
| 39, rigid | 0.896 | 22.098 | 0.896 | 21.089 | −2.703° | −3.615° |
| 39, seed 22613 | 0.552 | 0.451 | 0.277 | 0.424 | −1.520° | −3.387° |
| 39, seed 41337 | 0.481 | 0.964 | 0.243 | 0.537 | −1.633° | −3.621° |

During the [common turn at 54 ps](../reports/flexible-fast.json), removing the tip rows lowered both measures of peak force at both seeds. Both mobile followers fell short of the −2.5° target. The intact part tracked it a little more closely.

During the [39 ps collision interval](../reports/flexible-collision.json), the rigid model predicted a large intact force peak that **did not recur** in either mobile trajectory. The edited geometry still had lower mean contact and lower 0.1 ps peak, with inconsistent instantaneous peak ordering. The intact follower moved within 0.16° of the −3.462° target, while the tip edit fell short by more than 1.8°. Its incoming speed was also lower in magnitude (0.00785 versus 0.01086 rad/ps). Low contact here can mean that less motion reached the output. Each independent preparation covers only six ps. These data cannot say whether the intact machine would survive a fully flexible turn.

### Testing two policies with mobile atoms

Use the two machines in the [changing-load comparison](#prospective-comparison), with each search's own cuts, mounting and recorded incoming speed. The [fixed protocol](../configs/segment-policy.json) applies the same AIREBO test to both. These searches have different priors but the same number of calls. The diagnostic tests the two exported results. It cannot establish the effect of training over independent requests.

For each original 900 pN nm, 50 ps per tooth trajectory take the **first maximum of the rigid contact** within common travel. Center a six-ps interval on its time rounded to the nearest ps and clip to the recorded range. Test both machines at each of those two times. The uniform solution and its rigid curve were available when this rule was set. The learned assembly and both flexible runs were still pending. If both peaks give the same time, report one distinct interval.

Open the non-parent contacts and relax each pose independently. Use two new Langevin seeds, 32,341 and 55,123, across the four initial conditions. Keep the other thermal settings fixed. The primary quantity is the largest moving 0.1 ps mean of net contact magnitude. Subtract the uniform machine's value from the model-guided machine's value in each matched comparison and average. Large instantaneous force, lost rotation, damage at the bushing and numerical work imbalance remain visible in the individual records. The two seeds sample thermal sensitivity within a single local interval.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/policy_windows.py select
for window in policy-model policy-uniform
do
  save="runs/policy-windows/$window"
  for design in model-full uniform-full
  do
    python scripts/open_contacts.py "$design" --config "$save/selected.json" --source artifacts/examples --dest "$save"
    python scripts/flexible_segment.py "$design" warm-a warm-b --config "$save/selected.json" --dest "$save"
  done
  python scripts/segment_report.py --config "$save/selected.json" --root "$save" --dest "artifacts/atompile/mobile-$window" --report "reports/flexible-$window.json"
done
python scripts/policy_windows.py report
```

#### Measured peak contacts

The model-guided design had the larger peak in the [earlier window](../reports/flexible-policy-model.json) and the smaller one in the [later window](../reports/flexible-policy-uniform.json). The [prespecified average](../reports/flexible-policy.json) was **2.223 nN** for the model start and **1.790 nN** for the uniform start, a difference of +0.433 nN. The inversion between windows is larger than that average.

| Interval | Search start | Rigid peak | At 300 K, seed 32,341 | At 300 K, seed 55,123 | Output travel at 300 K |
| --- | --- | ---: | ---: | ---: | ---: |
| 229–235 ps | Model | 7.465 | 1.722 | 2.170 | −1.68°, −1.43° |
| 229–235 ps | Uniform | 0.821 | 0.938 | 0.493 | −2.30°, −3.05° |
| 374–380 ps | Model | 3.930 | 2.497 | 2.504 | −1.66°, −1.74° |
| 374–380 ps | Uniform | 6.564 | 2.789 | 2.941 | −0.99°, −1.07° |

All three force columns use the largest moving **0.1 ps mean** in nN. The instantaneous rigid maxima used to select these intervals were 7.492 nN at 231.63 ps for the model and 6.576 nN at 377.19 ps for the uniform search. The largest instantaneous net contact in the eight mobile runs was 4.439 nN.

The target travel was −2.70°. Every output moved forward, with substantial lag at some contacts. No saved frame showed a bond over the cutoff. Replaying the driven frames gave a maximum internal-force discrepancy of 1.58 × 10⁻¹⁰ eV/Å. End-of-window energy residuals were within 0.014 eV. The two designs spent very different fractions of these six ps drawing on stored energy. One window had negative net motor work while the load still absorbed work. These short slices cannot yield a cycle efficiency. They sample two contacts on one design problem and do not estimate wear.

## Complete cycles on held-out meshes

The [placement experiment](training.md) uses two-pitch trajectories for training, validation and testing. Before selecting the final adapter we specified a second [transfer study](../configs/transfer.json). Its primary comparison is mean delivered fraction with failed cases scored zero, for self-play minus supervised, one proposal each. No results of this study can change the selected deployment checkpoint.

Select three of the original test requests in every cell of mesh, signed load and speed. Sort within a cell by SHA-256 of `held-out-turns-v1`, a zero byte and the example ID. Take the first three regardless of their answer, simulated performance or feasibility. With three unseen meshes, four signed loads and two speeds this gives 72 requests. Simulate S8–H16 and H16–S16 for 16 pitches, S16–S32 for 32. Keep the original language prompts and the library rotors in the benchmark. The assemblies extracted from the beam are a separate experiment.

- Run nominal operation with the original sign of rotation and a warm start. Use a 5 fs maximum step. Repeat nominal operation for the first request per cell at 2.5 fs as a numerical check.
- At 36 ps per pitch, raise load magnitude by 35%. Shift the spacing by −0.19 Å, axial position by +0.71 Å and contact lengths by +0.5%. In a second such trial invert all three deviations.
- Try a cold launch at 36 ps per pitch with the original load reversed and no displacement. This adds half a pitch time to ramp up. Its load and speed depart from the original request.

Keep the support limit and priority of each request. Use the [same criteria](#work-and-admissibility) throughout. Each program faces the same four cases. A repeated program on a request reuses the same measurement, including failures. Repeat the paired comparison 4,096 times, resampling requests within cells. Use the 5th and 95th percentiles to measure sensitivity to request sampling. Three strongly related meshes cannot establish generalization to unrelated mechanisms.

Compare the fixed center, a reproducible uniform action, the original model and the two trained policies at one call. With five calls, compare supervision and self-play rankings, the standalone editor and the editor starting with the self-play proposal. Pick the first maximum short-run robust score in each sequence. A final control searches all 75 programs on the short-run grid. Even this control has no access to the longer trajectories before choosing.

After the [editor evaluation](#a-five-call-editor), run the following. The cycle script rechecks the prompts, rankings, actions, selected checkpoints and short simulations before starting. Every completed measurement is resumable.

```sh
python scripts/transfer_turns.py --workers 4
python scripts/transfer_turns.py --verify --export artifacts/atompile/cycles
```

To split the simulations across CPU hosts, run `--prepare` first. Copy the resulting `runs/transfer/recipe.json`, reference table, configuration and simulation code. Use `--partition 0 48 --plan-sha256 "$sha"` and `--partition 48 72 --plan-sha256 "$sha"` on the two hosts with the printed plan digest. Gather the resulting JSON files under `runs/transfer/runs` and run `--combine` on the original host in place of the first command. Keep every proposal for a given request on the same simulator build. The audit checks the time step, power balance and eligibility conditions for each placement in every case. It includes the simulator build digests and the composition of the long-run comparison in the report.

### What survived a full cycle?

The [complete measurements](../reports/transfer.json) cover 514 distinct placements. Reusing identical choices across policies gave 2,230 simulations and 180,371,803 time steps, including refinement. Each row below scores four cases on each of 72 requests. **Credit** averages the delivery fraction with failures counted as zero. The second column counts requests where every one of the 36 short cases succeeded. The fourth counts requests where all four longer cases succeeded. The short and long panels test different conditions.

| Proposal policy | All short / 72 | Long passes / 288 | All long / 72 | Credit |
| --- | ---: | ---: | ---: | ---: |
| Central placement | 5 | 64 | 9 | 0.12994 |
| Uniform | 6 | 58 | 8 | 0.12235 |
| Original GPT-OSS | 6 | 59 | 6 | 0.12780 |
| Supervised | 9 | 69 | 10 | 0.15918 |
| Self-play | 13 | 70 | 7 | 0.16143 |
| Supervised, five | 15 | 70 | 10 | 0.15961 |
| Self-play, five | 14 | 71 | 9 | 0.16323 |
| Small editor, five | 15 | 78 | 13 | 0.17911 |
| Self-play opening, then small editor | 16 | 77 | 11 | 0.17805 |
| Best short score among all 75 | 19 | 71 | 11 | 0.15189 |

The main comparison gave **+0.00225** credit for self-play relative to supervision, with a paired 5th–95th percentile range of **−0.01319 to +0.01792**. Of 72 requests self-play won 10, tied 50 and lost 12. The same comparison to the original GPT-OSS gave +0.03363 (+0.01595 to +0.05139). The longer test supports a benefit from the combined training. It leaves the separate contribution from self-play unresolved.

The nominal run is directly comparable across durations. Self-play passed 33 nominal two-pitch trials and lost 18 of those passes over a full cycle. Supervision passed 30 and lost 15. Neither recovered a failure. At half step on the 24 prespecified nominal requests, one decision changed for self-play and none for supervision.

H16–S16 accounted for 68 of the 70 self-play passes. Two came from S8–H16. No method passed any of the 96 S16–S32 cases. Even the 75-call control chooses by **short** score and does not establish whether a long-run feasible design exists. The five-call editor here is the small placement policy. The [separate language feedback study](revision.md) uses new grids.

## Slowing the largest pair

The full-cycle failures of S16–S32 prompted a separate exploratory study. The original 63,886-site follower is one connected component. Its maximum tip radii range from 90.85 to 93.38 Å. After removing the first angular harmonic from each tooth’s mean of the eight outermost radii, tooth zero remains about 1.73 Å high. The smallest previous rotors have smaller variations. This is a geometric observation, and does not identify a cause of failure.

At 50 ps per pitch, 900 pN nm and an 8 nN reaction limit, only three of 79 exploratory placements completed a cycle. All three exceeded the limit. Moving the axis to minimize radial runout or to reduce the largest projected radius, with and without tooth edits, produced no passes among 360 trials including original-axis controls. Larger axial offsets did not rescue the tested fast drives. In a 256-trial follow-up that also varied speed, seven trials passed at 125 ps per pitch. These trials determined two mounts and the edits below. They are excluded from the new comparison.

The [screening archive](../examples/large/pilots.json.gz) contains the exact programs, lengths, speeds and outcomes of all 695 trials, including failed and repeated controls. Read the [summary](../reports/large-pilot.json) for the fitted axes and the seven passing rows. In `pivot`, the last two entries of `variant` select the axis of the driver and follower respectively. Zero uses the original axis, one removes the estimated first harmonic of the outer radius and two minimizes the largest linearized radius. The correction is calculated from the original part and applied to the entire edited rotor. The measurements are exploratory, with the pilot axis changes excluded from the new comparison.

To reconstruct the lower-peak pilot on the original axes, run the following. Use `edge 51` for its separately selected intact control. A second build reproduced the edited example's 4,000 ps turn, 5.5344 nN peak and 0.47926 delivery to better than 10⁻⁸ in both metrics.

```sh
python scripts/large_pilot.py --repeat edge 170
```

### Large rotor protocol

Cross the two installations with four pairs of tooth programs in [the fixed plan](../configs/large.json). The compact mount is the edited pilot with the lowest passing peak. The wide mount is the only passing intact pilot. Driver 60 removes all ten recurring row families on S16, and follower 57 removes the four end rows on S32. Include each intervention alone and both unmodified parts at both mounts.

Use 32 fresh setups, eight per signed load, with up to 0.20 Å spacing errors, 0.75 Å axial errors and 0.8% interaction width changes. Vary incoming phase by integer driver teeth with the corresponding change in follower index. Within each setup, run every assembly at 50, 80, 100, 125 and 150 ps per pitch, each for 32 pitches. All start at the nominal speed. Repeat two setups per load with the step halved to 0.01 ps. Keep every failure.

Compare the two edited parts in the compact mount with both intact parts in the wide mount. The primary quantity is the delivered fraction with failures credited zero at 125 ps per pitch. Use 8,192 paired resamples of whole setups within signed load. Report the two same-mount comparisons, each single edit, and the speed sweep as secondary results. This describes one pair, selected after exploratory measurement. It cannot change any language-model selection or score.

Run the full study on one simulator build. The [exporter](../src/atompile/large.py) rebuilds the four edited or intact parts and checks the stored work and geometry identities. The two AtomPile configurations are `large_parts` and `large_cycles`.

```sh
python scripts/large_cycles.py --workers 4
python scripts/large_cycles.py --verify
python scripts/large_report.py
python scripts/large_report.py --verify
```

### The large pair at five speeds

Across [1,600 trials](../reports/large.json) and 282,864,873 integration steps, **small changes in both speed and mounting changed which edits helped**. Each cell below counts passes out of the same 32 installations at that pitch time. A larger time means a slower driver.

| Installation and tooth cuts | 50 ps | 80 ps | 100 ps | 125 ps | 150 ps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact, intact | 0 | 0 | 0 | 1 | 8 |
| Compact, driver | 0 | 0 | 5 | 28 | 32 |
| Compact, follower | 0 | 0 | 0 | 2 | 12 |
| Compact, both | 0 | 1 | 11 | 25 | 32 |
| Wide, intact | 0 | 0 | 0 | 2 | 19 |
| Wide, driver | 0 | 0 | 3 | 3 | 4 |
| Wide, follower | 0 | 0 | 0 | 8 | 28 |
| Wide, both | 0 | 0 | 5 | 3 | 5 |

At **125 ps**, the planned comparison gave mean credit of 0.3931 for both cuts on the compact mount and 0.0294 for intact gears on the wide mount. The paired difference was +0.3638 with a 90% interval from +0.3217 to +0.4056. The two successful controls were also successful with the edited design. Two shared successes give little precision for comparing efficiency. Cutting only the driver on the compact mount gave the highest pass count at this speed and mean credit of 0.4050. Transferring those driver cuts to the wide mount lost 25 passes.

At **150 ps**, the two cuts on the compact mount passed all 32 setups. The wide intact control passed 19. On those 19 common successes the mean delivered fractions were 0.6496 and 0.5142 respectively. This was a secondary comparison. Both geometry and mounting changed. The edited pair has 73,560 atoms, down from 75,192.

Half steps retained 308 of the 320 sampled pass decisions. At 150 ps the compact edited pair passed all eight repeats at both resolutions. The control went from four to five. The comparisons use one warm-start cycle with a prescribed driver speed. They measure the rigid simulation under the specified operating conditions. None of these interventions is a language-model prediction.

### Turn the S16–S32 gears

Open [one full rotation](../examples/large/assembly.html) locally. Try **Compact · intact** and jump to the peak load. Keeping the shafts close together without editing the teeth drives the bearing reaction to 8.29 nN, above the 8 nN limit. Cutting the driver reduces it to 5.01 nN. Cutting both gears brings it to 4.37 nN and lifts delivery from 45.9% to 61.4%. The wide intact control passes at 7.30 nN and 49.2% delivery.

These [four nominal runs](../reports/large-example.json) use an unperturbed mount, a +900 pN nm reference load and 150 ps per pitch. Each follows the 32-tooth gear through one turn in 4.8 ns. The saved [coordinates](../examples/large/compact.xyz) and [bonds](../examples/large/compact.mol) describe the double edit at its starting pose. The viewer draws the actual sites under rigid motion. The installation grid and cut library come from the simulation search.

From the project root after [building the simulator](../README.md#try-it), use new output directories.

```sh
nanollm large artifacts/demo-big/both
nanollm large artifacts/demo-big/wide --mount wide --cuts stock
nanollm large artifacts/demo-big/driver --cuts driver
nanollm large artifacts/demo-big/stock --cuts stock
nanollm view artifacts/demo-big/compare.html artifacts/demo-big/both \
    artifacts/demo-big/wide artifacts/demo-big/driver artifacts/demo-big/stock \
    --labels "Compact · both cuts" "Wide · intact" "Compact · driver cut" "Compact · intact"
```

Use `--pitch 125` to drive faster, `--load -900` to reverse direction or `--dt 0.01` to halve the step. With `--cycles 3` the command scores the whole trace once. The stricter test below also evaluates each rotation individually. The separate `nanollm challenge` command takes the smaller S8–S16 designs.

### Can the large pair keep turning?

The [next study](../configs/long-drive.json) examines the slower, 150 ps setting over **three consecutive follower rotations**. A run lasts 14.4 ns and six driver turns. The drive never stops to reset the mesh or replenish the follower’s kinetic energy. Use all 16 even starts for each of the four signed loads, replacing the earlier odd starts. Draw fresh independent errors within ±0.24 Å in spacing, ±0.90 Å along the shaft and ±1% in contact width. Match these perturbations across all four designs.

Compare the compact assembly with both edits against the wide intact one. For the primary estimate, require all three individual cycles and their union to pass. Use measured load work over total positive input work and net drawdown of stored mechanical energy. Score any failure zero. Report paired differences on 64 installations with 8,192 resamples within signed load. Separately compare pass fraction and delivery on common passes. Include the intact compact mount and the driver-only compact edit as controls.

On a fixed quarter of the starts, halve the integration step. On the same subset compare the warm start with accelerating from rest over one pitch time at the original step. The acceleration adds half a pitch time to the first cycle. Keep both checks separate. Selection of this speed, these edits and these two mounts used the one-cycle results. This test measures repeatability on one gear pair.

Once all trajectories are on disk, rebuild the table on the original host. The [archive reader](../src/atompile/long_drive.py) rechecks the start phase, prescribed rotation, target direction, reaction peaks, work balance and mechanical acceptance of each saved cycle. The instantaneous torque samples are sparse. The full integration supplies the motor work integrals.

```sh
python scripts/long_drive.py --workers 4
python scripts/long_drive.py --verify
python scripts/long_report.py
python scripts/long_report.py --verify
```

To check the table on another architecture, copy `artifacts/atompile/long-drive` and the original reports. Use `python scripts/long_report.py --verify --portable` with the same source revision, reference data and NumPy version. This checks every row against the study receipt and rebuilds the statistics. The two native library digests must still match the recorded recipe. Only the comparison to the locally built binaries is skipped.

### Three turns without a reset

The [measurements](../reports/long-drive.json) cover 384 trajectories and 322,800,000 integration steps. Counts through each turn require all earlier turns to have passed. The overall run also had to pass. Peak reaction is the mean of each passing run’s maximum. Mean delivery on passing runs uses a different subset for each design.

| Mount and tooth choices | Through turn 1 | Through turn 2 | All 3 / 64 | Peak reaction | Delivery on passes | Delivery with failures at zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide, intact | 42 | 32 | 29 | 5.99 nN | 56.13% | 25.44% |
| Compact, intact | 15 | 10 | 9 | 7.07 nN | 55.99% | 7.87% |
| Compact, driver cut | 64 | 64 | 64 | 4.81 nN | 58.51% | 58.51% |
| Compact, both cut | 64 | 64 | **64** | **4.14 nN** | **61.73%** | **61.73%** |

Both compact edits together beat the wide intact design in delivered fraction with failures at zero on all 64 matched installations. The average difference was **+36.30 percentage points** [33.04, 39.64]. On their 29 common successes the gain was +13.52 points [12.83, 14.22], from 56.13% to 69.65%. The compact intact controls lost six of their 15 initial passes on later turns. Simply bringing the original gears closer together hurt reliability.

At the compact spacing, cutting the driver alone was sufficient for the observed reliability gain. Editing the follower as well increased mean delivery by another 3.23 points [2.98, 3.47]. This comparison includes all 64 installations. It avoids conditioning on just the cases where an intact pair still worked. Brackets are paired 5th and 95th percentiles for the given speed and loads.

On the same 16 installations, both edited variants passed every test at half the step and every acceleration from rest. For the two-cut design the mean delivery was 62.0500% at 20 fs, 62.0498% at 10 fs and 61.84% starting from rest. Step refinement changed four wide and two compact intact verdicts. The relative stability of the edited designs over 14.4 ns leaves longer-term behavior, flexing and motor dynamics open. The [geometry search](#slowing-the-largest-pair) produced these candidates before the three-turn test.

### Can the 32-tooth output maintain its speed without an imposed input?

The three-turn result used an actuator that could deliver whatever torque the gears demanded. The [next comparison](../configs/large-motor.json) freezes the same four designs and all the same installation errors. Apply a steady input torque, a viscous load, and a 100 N/m translating output guide with damping ratio 0.3. Let both angular speeds vary for a fixed 14.4 ns. At the target pitch that is enough time for exactly three output turns. Measure actual travel, including any stall or slip.

The primary measure is load work divided by the ideal work, capped at one, with zero for a failed drive. Use the [joint motor and support gates](radial.md#release-both-constraints) on the full run. Compare both compact cuts with the wide intact gears in each of the 64 warm setups, then repeat the existing 16-case subset at half the integration step and from rest. Ten samples per nominal pitch plus time boundaries and peaks give a record of the rotating shafts and guide. A start from rest receives no prescribed acceleration. These are matched mechanistic checks on known installations, with no new selection of designs or operating speeds.

To reproduce the matched trial, first build the large-rotor and three-turn tables above. Use the same versions of NumPy and the native libraries. The exporter checks both polar moments from the atom positions, verifies loads and support forces against the saved motion and checks each setup against its prescribed-speed measurement.

```sh
python scripts/large_motor.py --workers 6
python scripts/large_motor.py --verify
python scripts/large_motor_report.py
python scripts/large_motor_report.py --verify
```

On another architecture, add `--portable` to the final command to check the imported data against the report while allowing a different native build. See [the table guide](../cards/atompile.md#maintaining-speed-with-a-constant-input-torque).

#### When the motor must supply the torque

The [paired motor study](../reports/large-motor.json) recorded 322,560,000 integration steps and retained 371,384 samples. All 64 two-cut warm drives ran to 14.4 ns. Fifteen missed the second-half speed requirement. The actual rotation count below includes every drive. A pass allows speed error and does not require three complete revolutions.

| Design | Passes at prescribed speed | Passes under steady torque | Mean turns under torque | Mean work credit |
| --- | ---: | ---: | ---: | ---: |
| Wide, intact | 29 | 0 | 0.921 | 0 |
| Compact, intact | 9 | 0 | 0.150 | 0 |
| Compact, driver relieved | 64 | 31 | 2.693 | 0.4205 |
| Compact, both relieved | 64 | 49 | 2.735 | 0.6721 |

Each column uses 64 matched installations. The two-cut design gained 0.6721 credit over the wide intact design [0.6165, 0.7381]. Relieving the follower in addition to the driver gained 0.2516 [0.1703, 0.3446] and preserved all 31 driver-only successes. On those 31 shared passes, mean delivery rose from 90.74% to 92.29%, mean peak support force fell from 4.75 to 3.92 nN, and mean guide dissipation fell from 4.86 to 4.31 eV. The intervals are paired 95% bootstrap intervals within signed load. Conditioning the delivery comparison on both passes excludes the 18 additional successes.

All 64 decisions in the 16-installation subset across four designs were unchanged at 10 fs. With both cuts, mean credit on this subset changed from 0.711970 to 0.711918. Starting from rest at 20 fs instead lost three passes and gained one. The two-cut design passed 11 of 16 from rest, the driver-only version 4 and the two intact versions zero. Different starting conditions can matter more than reducing integration error.

The fixed-speed and steady-torque experiments differ in actuator and guide motion. The comparison cannot attribute the entire change to either one in isolation. Both use rigid rotors and an approximate potential. The next [commissioning experiment](commission.md) asks whether a model can choose adjustments from a short steady-motor reading.
