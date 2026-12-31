# How much brake work can we get from each kilodalton?

[Tom Moore’s drawings](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) include an eight-tooth S8 and a sixteen-tooth H16. Keep the original driver. Try the original follower, a wheel with trimmed teeth, one with regular openings and one with an irregular body. Give each pair the same motor and the same search over shaft locations. Can the lightest design deliver more useful work per unit of moving mass than the intact pair?

| Follower | Moving atoms in the pair | Pair mass, Da | What changes |
| --- | ---: | ---: | --- |
| Intact H16 | 16,400 | 141,525.280 | Original parts from the drawing collection |
| [Shims](shims.md) | 15,792 | 136,335.168 | Tooth mask 963, solid body |
| [Ring 94](service-motion.md) | 15,114 | 127,773.596 | Same trimmed teeth, repeated cuts |
| [Move 42](trim-exchange.md) | 14,645 | 122,294.479 | Same trimmed teeth, irregular cuts, six-carbon exchange |

The [protocol](../configs/common-drive.json) pins the element, coordinate and bond arrays. Mass includes every hydrogen cap on both moving wheels. We use the original coordinates for all four bodies. The motor, sensors, bearings and housing are external. The intact control pairs two published parts in our fixture. It makes no claim about the performance of a complete machine of Moore’s design. [Source license](../third_party/Diamond_Machine_Parts.LICENSE).

## One search per pair

At each of 13 shaft separations between 78 and 86 Å try three axial shifts, −5.75, 0 and +5.75 Å. Keep the [same register and starting teeth](service-motion.md) across the comparison. For each placement, hold the driver and find the follower's local equilibrium under zero external torque. Use the original connected seating basin around nominal phase. A missing seat counts as a failed start. There is no extra positioning move or restart.

Run both directions from rest at even positions 0 through 14 for one 672 ps interval at 5 fs. Rank the 39 placements of each design by passes, then by positions working both ways, then total brake work with failures set to zero. Break ties by least squared distance from the old 81.5, −5.75 Å setting, then smallest separation and lowest signed axial shift. Publish one choice per drawing, including any that never pass. Freeze that table before running the longer comparison.

## Same brake, same motor

Use viscous drag rated at 1,070 pN nm at one output turn in 672 ps. Actual brake torque depends on motion. Start at 535 pN nm in the requested direction. At 2, 4, …, 82 ps, read both signed speeds as fractions of their respective targets. Multiply the motor torque by the factor `clip(1 + output fraction − input fraction, 0, 1)` until the next update. Restore full torque at 84 ps and leave it on. The speed readings and actuator have no assigned energy cost. The [previous controller comparison](sparse-feedback.md) informed this choice.

Apply the original limits separately in every interval. Require a full interval, ratio within 5%, mean speed within 20% of target, second-half speed within 10%, phase error at most 0.30 pitch, support at most 8 nN, minimum scaled clearance at least 0.68 and a consistent energy balance with relative error at most 0.005. Charge positive motor work and any net decrease in stored mechanical energy against 80 eV in each interval. Include the release checks. A failed interval invalidates the whole attempt, even if the wheels recover.

## What would count as a win?

Run **three consecutive intervals** from a single start, with no reset of angle, velocity or brake. The primary comparison is Move 42 against intact H16 at each pair’s chosen setting on the 16 starts at odd positions. For each start use the smaller of the two recorded totals of brake work at 5 and 1.25 fs, divided by three. If either calculation fails, credit zero. Average those 16 values, including zeros, then divide by the combined mass in kDa. We require both a strictly higher score and all 16 passes for a primary win. Report unscaled work, actual brake torque, energy charged and paired differences as well. A gain over the intact pair alone cannot establish a benefit over regular cuts.

Also run the even positions, both directions, and repeat the full 32 starts after moving the chosen spacing by −0.25 and +0.25 Å, reseating each time. Count the nominal and perturbed passes out of 96. A robust win requires the primary win, 96/96 on Move 42 and a higher score across all 96. As a separate control run all positions at the chosen setting with full torque from the start. The two timesteps and reversed job order on the same computer are numerical checks. They do not add independent physical observations.

These are **familiar drawings**. The odd positions are reserved from this placement search only. Related runs at the original fixture helped develop the motor, geometry and benchmark. Report every setting and every miss. The search is finite and the two axes are fixed in space throughout each drive. This is a rigid contact model. Body cuts can change inertia, but the solver cannot measure spoke flex, heating, wear or strength. The swept bounds of atom centers describe size without any extra housing clearance. This test asks about mass and work, with no common size cap.
