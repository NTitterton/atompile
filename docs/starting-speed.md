# Why do reverse starts fail?

The [4:1 controller](feedback.md#did-live-feedback-improve-the-drive) passed 15 of 16 ordinary starts and none of eight reverse starts. Those commands differ in four ways. Reverse uses a negative command, starts motionless, begins in an unloaded contact and uses a lower bias gain. A comparison of those two cells alone cannot tell whether the teeth work better in one direction.

## Separate direction, seating and speed

Keep the existing 198,230-site assembly, input speed feedback and the positive command's bias gain of 1.4. Control both signs at the same 150 ps per pitch and load magnitude of 1,620 pN nm. Rerun each of the nine familiar development installations, keeping the tooth, misalignment and contact scale fixed. The [plan](../configs/starting-speed.json) crosses three choices on every installation.

| Factor | First condition | Second condition |
| --- | --- | --- |
| Command on the input shaft | Positive | Negative |
| Starting speeds | Both shafts at rest | Both at their signed target speeds |
| Initial engagement | Seat with zero external torque | Seat against the signed design load |

The second seating method uses exactly the phase that balances the nominal load at the chosen angle. It can also start at rest. The drive always uses the same viscous load after release, so torque opposing motion is initially zero at rest. In the other mixed condition the wheels start spinning at an engagement found while unloaded. These are diagnostic initial conditions. Neither scheme simulates an actuator preparing or spinning up the rotors.

Give all conditions the same 4.8 ns. Use the [published gates](radial.md#release-both-constraints), including the same clearance, phase, speed and energy checks. Count a stall when the magnitude of the average signed speed fraction in the second half falls below 1%. Charge every decrease in stored energy along with positive input work. For sensitivity, charge the full cost of starting kinetic energy in place of its net drawdown, with no additional credit for motion at the end. No energy recovery is assumed. Compare a 10 fs time step with 5 fs. Treat these as repeated measurements on a development panel.

The [two-direction game](bidirectional.md) keeps both initial speeds at zero and changes the layout.
