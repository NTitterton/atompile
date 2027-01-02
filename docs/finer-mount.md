# A third integration step for the split wheel

The [shaft spacing test](split-mount.md#two-additional-starts-across-all-three-spacings) gave the split wheel 30 starts and its parent 28 when both time grids had to pass. At 5 fs alone they tied. At 1.25 fs alone the split wheel led 31 to 28. Three reverse launches changed grade between the grids. This follow-up asks whether the lead survives a further halving of the shorter step.

## The decision before running

**Count the same starts across three spacings and three integration steps.** Each start fixes one of 16 openings and one of two directions. For a given wheel the start must pass nine launches, including the new 0.625 fs runs at 80.25, 80.50 and 80.75 Å. The split wheel must keep strictly more of these starts. A tie misses the primary target.

This [protocol](../configs/finer-mount.json) follows the earlier result. The 0.625 fs grid is new. The drawings, spacings and 384 earlier feedback launches are known. We will measure every one of the 192 combinations again at the new step, including the cases the earlier grids agreed on.

| Fixed quantity | Value |
| --- | --- |
| Initial condition | Same seated pose, both rotors at rest |
| Pair mass | Split 121,984.124 Da, parent 121,998.151 Da |
| Axial offset | −5.75 Å |
| Motor | Up to 535 pN nm in the requested direction |
| Feedback | Update every 2 ps for 84 ps, then apply the full command |
| Brake | Viscous drag rated at 1,070 pN nm at one output turn in 672 ps |
| Trial | Three uninterrupted intervals of 672 ps |
| New integration | 1,075,200 steps per interval |

The stricter target requires a lead, all 32 starts and more mean credited work per kDa. At each spacing keep the lowest mean interval work among the three steps, with zero if any launch misses a limit. Average across all 96 cases per wheel. For context, report the three-spacing count at each step, the intersection of the two finer grids and each change of grade. We exclude the earlier immediate-torque control because the question concerns the feedback drive.

## Reproduce the calculation

The [runner](../scripts/workshop/finer_mount.py) reads the released [Split Tolerance](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-tolerance) atom tables. It rebuilds the mesh and initial seating from the same geometry. The [integrator](../src/nanollm/workshop/finer_mount.py) uses the same native governor and computes a fresh control history on each grid. Replaying those commands from rest must reproduce the controlled portion of the trajectory. The [scorer](../src/atompile/finer_mount.py) checks motor decisions against the observed speeds, reconstructs the signed work, checks interval endpoints and grades the three intervals under the original limits. A missed limit earns zero even when the solver completes.

The four controls use the parent at opening 1 forward at the central spacing and the split wheel at opening 0 in reverse at the widest spacing. Both earlier time steps must match the original records exactly. This includes a change of grade on the split wheel.

Use the [CPU checkout and native contact kernels](../AGENTS.md#which-native-code-do-i-need). From the repository root, prepare the original measurements and controls.

```sh
python scripts/download_experiments.py split-tolerance
manifest=2b61a5f8cf3a8ff12860ee2556aa3b61ff53e3669bc1b9dedd2f845c8ccce598
script=scripts/workshop/finer_mount.py
python "$script" inputs --manifest "$manifest"
python "$script" control --manifest "$manifest" --workers 2
```

For a fresh run in a directory without the two output reports, keep the same controls and complete both traversals.

```sh
for phase in measure repeat record verify
do
    python "$script" "$phase" --manifest "$manifest" --workers 2 || exit 1
done
```

At most 619,315,200 integration steps and 25,804,800 controller steps are required per traversal. The second traversal reverses the launch order. Exact replay on this hardware checks reproducibility. Even full agreement on all three steps would leave uncertainty about finer steps, other placements and the behavior of a flexible machine.

## Two more starts across all nine settings

**The split wheel kept 30 of 32 starts and its parent kept 28.** Requiring all nine launches per start kept exactly the earlier set of successes for each wheel. The split wheel gained opening 1 in both directions plus 4 and 15 in reverse. It lost 0 and 3 in reverse. It met the primary target and missed the stricter one. Across the 96 cases per wheel, credited work rose from 0.296612 to 0.306370 eV per interval per kDa, a 3.29% increase. That advantage comes from which starts succeed. Over the 89 cases both wheels passed, the sum of mean interval work for the split wheel was 0.076 eV lower before dividing by mass.

| Time steps required at all three spacings | Parent | Split |
| --- | ---: | ---: |
| 5 fs | 30 | 30 |
| 1.25 fs | 28 | 31 |
| 0.625 fs | 30 | 31 |
| Both finer steps | 28 | 31 |
| All three | 28 | 30 |

**At the finest step alone the lead shrinks to one.** At 80.75 Å two of the parent's reverse starts passed at 5 fs, failed at 1.25 fs and passed again at 0.625 fs. At opening 1 the late speed in interval three went from 88.18% to 93.88% of target on the last two grids. At opening 15 in interval two it went from 87.42% to 94.38%. The lower limit was 90%. The split wheel at opening 0 in reverse passed both finer grids after missing at 5 fs. Those are the only three changes of grade in 192 cases. The intersection answers the registered question, but the parent still shows sensitivity to the time step.

[Read the counts and speed histories](../reports/finer-mount.json) or [download the new motor records](../reports/finer-mount.json.gz). The two traversals matched exactly on the Spark. Each used 619,315,200 integration steps plus 25,804,800 controller steps. An independent calculation from the traces recovered all pass sets, gains, losses and credited work. These are rigid gear simulations at discrete shaft positions.

## Can a different mounting recover the losses?

The [next test](mount-window.md) chooses a new center from the two original grids. Its five spacings include both edges and two new intermediate positions. We fixed the decision before grading the 0.625 fs runs.

[Explore the signed starts offline](../site/README.md#inspect-a-shaft-tolerance). Choose a position on the Split Paths start map, compare the interval readings at each spacing or download the measurements as CSV.

The [five-point windows](mount-window.md#the-near-edge-costs-more-than-the-far-edge) support keeping the original 80.50 Å nominal spacing among the three tested centers. The proposed center passed all 32 starts by itself, then lost 15 of them when its tolerance was included.
