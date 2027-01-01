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

## Can a different mounting recover the losses?

The [next test](mount-window.md) chooses a new center from the two original grids. Its five spacings include both edges and two new intermediate positions. We fixed the decision before grading the 0.625 fs runs.
