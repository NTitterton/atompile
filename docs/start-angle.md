# Can the same gear start both ways?

At each of 16 positions, the [step 33 gear](trim-service.md#can-step-33-start-under-load) could start under steady torque in **exactly one direction**. All 16 misses exceeded the support force limit. A gear can coast across a gap before it hits the next tooth. Can choosing the angle at rest reduce the impact?

This [follow-up](../configs/start-angle.json) uses the known step 33 outcomes. We included [move 42 at step 34](trim-exchange.md) because it passed all eight static tests at lower mass. We selected it while the [drive study](exchange-drive.md) was running. Free 92 and Ring 94 are the two controls from [Service Motion](service-motion.md). All four pairs have the same outer teeth. The repeated drawings test transfer across interiors and inertia, with no independent sample of teeth.

## Keep the start fixed or choose it for one direction

Keep the driver fixed at its original position. Set the follower at rest, then release it as the motor applies a steady signed 535 pN nm. There is no holding torque during the launch. Keep the viscous brake rated at 1,070 pN nm, the shaft spacing, the axial shift and all 16 positions. The signed values below refer to external torque on the follower **before** launch. Positive input turns the follower in the negative direction.

| Method | Starting angle | Must the operator know the intended direction? |
| --- | --- | --- |
| Unloaded | Existing contact energy minimum at zero holding torque | No |
| Middle | Angular midpoint of the equilibria at +1,070 and −1,070 pN nm | No |
| Quarter | Equilibrium at 267.5 pN nm with the sign of the motor | Yes |
| Full | Equilibrium at 1,070 pN nm with the sign of the motor | Yes |
| Opposite | Equilibrium at 1,070 pN nm with the opposite sign | Yes |

Middle places the gear at **the same angle** for both commands at a given tooth pair. A fixture must hold that angle until release. The last three methods permit different angles for the two commands. Full versus Opposite checks whether the choice of side matters at the same nominal holding torque.

## Account for setup

From the unloaded angle to each chosen angle, sample the direct arc at 257 evenly spaced positions including both ends. Save the contact energies, minimum separation ratio, force magnitudes and torques at both shafts. Reject setup if any sampled support force exceeds 8 nN, the separation ratio falls below 0.68 or the absolute offset exceeds 0.30 pitch. Count an unresolved seat as a miss.

Add every positive increment in contact energy on this path to the usual supply estimate for the launch. Keep the original 80 eV cap. Do not subtract downhill work. Charging for preparation and then retaining the motion charge for any drop in stored energy can count some work twice. Sampled static forces and work do not include inertia or losses of a positioning device. There is no claim about the cost or practicality of building one.

## Decide before measuring

The primary comparison is **Middle against Unloaded on step 33**. Compare the number of cold torque starts passing at both 5 and 1.25 fs. Report individual gains and losses and how many of the 16 positions support both directions. Compare Full separately with Unloaded and Opposite. Repeat the same comparisons on move 42 and the controls.

The complete panel has 4 drawings × 5 settings × 16 positions × 2 directions × 2 step sizes, or 1,280 attempts. Reproduce it in reverse group order on the same Spark. Match the unloaded controls to the original records. Reuse each drawing's 32 moving torque and 64 prescribed-speed starts unchanged. A qualification requires all 128 starts at both steps, plus all eight original static tests. Keep direction-dependent preparation separate from a common angle. Never use the new results to replace the published scores for the unassisted starts.
