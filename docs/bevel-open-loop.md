# Does the flexible drive need feedback?

On [one flexible gear pair](bevel-launch.md#can-an-average-speed-reading-help), the input end reverses even while the teeth are turning forward. A high-gain controller reads the shaft every 0.5 ps and often asks for zero or maximum torque. Two simulations can also turn a small difference in this reading into very different commands.

This [follow-up](../configs/bevel-open-loop.json) uses the same assembly and initial motion. We specified it after reading the [eight 36 ps trajectories](../reports/bevel-pitch.json), while independent force checks were in progress. It tests two explanations for those results.

## Keep the initial torque throughout the run

Hold the first command for all 36 ps. Its magnitude is 1.25 times the nominal 810 pN nm load, or 1,012.5 pN nm. Keep the initial spin, motor inertia, viscous brake, flexible atoms and tube anchors unchanged. Compare with instantaneous and averaged feedback, both at gain 10. Recompute from the same initial state, checking that the first 0.5 ps of motion agrees with the earlier instantaneous run.

For each 0.5 ps interval, divide signed output travel by signed target travel and find the absolute error relative to one. Smaller is better. The primary comparison is the mean of these errors for the constant drive minus instantaneous feedback over all 72 intervals, averaging the two directions at 0.1 fs. Repeat at 0.2 fs. Inspect the work supplied, work at the brake, phase drift and peak mesh reaction before interpreting any change in tracking.

## Exchange the recorded motor commands

Look at the reverse launch with instantaneous feedback. The two timesteps first produced slightly different torques at 8.5 ps. At **24.5 ps** the difference exceeded a full nominal load. The 0.2 fs run cut torque to zero. The 0.1 fs run asked for 1.272 times the nominal load. Starting at 29.5 ps, the two simulations repeatedly chose opposite limits.

Hold the state and integration step of each run fixed at the exchange. Use the torque **recorded at the other timestep** for each remaining interval. This intervention can use the commands after 24.5 ps because those histories already exist. The resulting controller cannot be deployed on an unfamiliar history without first specifying its command sequence.

| State and integration step | Commands from 0.2 fs | Commands from 0.1 fs |
| --- | --- | --- |
| 0.2 fs | Original coarse history | First intervention |
| 0.1 fs | Second intervention | Original refined history |

For each of the four cells, compute the output error over the last 23 intervals. Within each row subtract the left cell from the right. Average these differences to measure the contribution of the command schedule. Similarly average the bottom minus top differences in the two columns. Their sum must recover the original difference between the two timesteps. The row difference includes the entire history up to the switch as well as the ongoing integration step.

Recompute the quarter picosecond immediately before the exchange. Check positions, velocities, forces and every scalar sample against the original before using any new command. The two interventions need 176,250 new force steps. The four constant drives need 1,080,000. This one design, starting at speed without heating, cannot establish numerical convergence or performance over a full turn.

## Reproduce the switch

The [runner](../scripts/bevel_open.py) reads the original Bevel Launch and Bevel Pitch folders on their simulation host. It checks their plans against the recorded trajectories, reads all 72 torque ratios and makes a separate restart chain. As with the previous simulations, use the [pinned LAMMPS build](bevel-flex.md#reproduce-the-comparison). The first two commands below advance a single reverse experiment from 24.25 to 24.50 ps and verify the overlap. Resume with the next command. Give simultaneous processes distinct `--name` values.

```sh
python scripts/bevel_open.py --name p59-refined-reverse-crossed --limit 1
python scripts/bevel_open.py --name p59-refined-reverse-crossed --verify --stop 98
python scripts/bevel_open.py
python scripts/bevel_open.py --verify
python scripts/open_results.py
python scripts/open_results.py --verify --recompute reports/bevel-open-loop-replay.json
python scripts/open_results.py --read
```

The [reader](../scripts/open_results.py) replaces the command at the switch with its original value on a copy of the final sample. The checksum of the positions, velocities, forces and full scalar sequence for that block must then equal the archived parent checksum. This allows an independent audit without redistributing all eight prior trajectories again. The motor supplies zero additional measurements to the controller after the switch. The remaining impulse and work calculations still use the changing motion.

In a [2 × 2 comparison](../src/nanollm/bevel/drive_response.py), a large effect of the commands can come from either or both integrations. Check the two differences within rows as well as their average. Opposite effects can cancel when we average the rows.
