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
