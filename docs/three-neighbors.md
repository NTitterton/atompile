# Can three neighboring teeth predict a clearance failure?

At opening 0 in [Opposite Teeth](opposite-teeth.md#a-pattern-in-the-neighboring-cuts), the cut at site 10 separated the 16 drawings that could not be repaired from the 14 that could and the 34 that already worked. After a 0.1% increase in brake rating, the partial repairs with cut 2 at site 8 still worked. The other ten failed.

We found that pattern after seeing the results. Those wheels varied sites 1 and 9. The other 14 positions were fixed within each background. An unobserved difference elsewhere on each wheel could have explained the pattern. This test keeps those other positions the same while varying the proposed three.

## Predict every outcome before turning a gear

Take a 16-tooth follower at opening 0 and drive it in reverse from rest at prescribed speed. Read cuts at sites **8, 9 and 10**, numbered from zero. Require the same prediction at both 5 and 1.25 fs.

| Cut at 10 | Cut at 9 | Cut at 8 | 925 | 925.925 | 929.625 pN nm |
| --- | --- | --- | --- | --- | --- |
| 0 | Either | Any | Fail | Fail | Fail |
| 1 | 1 | Any | Fail | Fail | Fail |
| 1 | 0 | 2 | Pass | Pass | Fail |
| 1 | 0 | 0, 1 or 3 | Pass | Fail | Fail |
| 2 or 3 | Either | Any | Pass | Pass | Pass |

The [protocol](../configs/three-neighbors.json) fixes **16 unseen backgrounds**. For each one, take all four cuts at site 8, two at site 9 and four at site 10. Keep the other 13 positions unchanged. Each setting therefore has 32 predictions per background. The rule predicts 20, 17 and 16 successes as the brake increases.

Draw 32 bits at a time with Python's Random seeded at 270102201. Interpret the result as a 16-digit base-four rim with leading zeros, then leave 8, 9 and 10 open. Reject a family if any member has at least 14 zeros, fails the earlier balance screen, has a rotation in the history, or shares a rotation with any other accepted completion. Include all [Reward Steps](reward-steps.md) test options and its exclusions in the history, so draw the backgrounds after those questions are public.

## What counts as a counterexample?

**One wrong prediction anywhere rejects the rule as stated.** That includes a disagreement between integration steps. Count exact backgrounds, missed successes, predicted successes that fail, agreement by brake and the smallest margin to the clearance floor. Keep each wheel, its brake settings and both integration steps together. A match across all 3,072 launches would be evidence for this tightly defined set of measurements. It cannot establish the rule for a continuous range of loads, a flexible machine or another starting direction.

Use the original direct contacts, fixed shafts, 81.5 Å spacing, −5.75 Å axial offset, half-pitch ramp and 16 pitches at 42 ps per pitch. Preserve the 0.68 separation threshold in units of pair contact length, 80 eV supply limit and every other [launch test](five-loads.md). Repeat in reverse order. Four historical backgrounds, indices 0, 14, 15 and 30, supply controls across the three brakes, two integration steps and all four earlier assignments at opening 0. Controls never enter the score.

The [pass or fail forecast](tooth-grades.md) will compare the trained designers and original model on these interventions. We will publish all forecasts before the new simulations.
