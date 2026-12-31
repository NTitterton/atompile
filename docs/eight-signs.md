# Which load will break the prediction?

When you cut two paths at once, the wheel can twist more than you would expect from either cut in isolation. [Four Cuts](four-cuts.md) already gives us a spring estimate of the response to eight loads on each of 207 balanced wheels. Eleven have a full force record. This leaves **196 wheels and 1,568 outcomes** to predict before we open their measurements.

We have two questions. Can a model estimate the chance that each test passes? Can a second model learn which test to question?

## The target

Take an unfamiliar wheel. Apply a torque of 1,070 pN nm along each of four diameters in both directions, one load at a time. The answer is **pass** only if a load settles without damage, the twist in that direction lies between 20 and 40 millidegrees inclusive, and the wheel recovers on release. A stopped or inconclusive solve gives zero credit. Keep it in the denominator. A missing record blocks scoring.

The [rules](../configs/eight-signs.json) fix one primary comparison. Compute the mean squared error of the predicted probabilities against those eight binary answers for each wheel, then average over the 196 wheels. This is the Brier score. A forecast of 0.9 costs 0.01 for a pass and 0.81 for a failure. Lower is better. Compare **GPT-OSS-120B after self-play** with a regularized logistic regression trained on exactly the same historical answers.

[All Cuts](all-cuts.md) tests the rankings fixed by an earlier experiment. Eight Signs uses the same new physical results to judge a different task. It cannot change that ranking experiment. We will publish all predictions before reading the force results on these 196 wheels.

## What is available before a force test?

| Training source | Wheel and torque combinations | Signed answers |
| --- | ---: | ---: |
| [Service loads](../reports/service-loads.json) | 36 | 288 |
| [Return exchange](../reports/return-exchange.json) | 21 | 168 |
| [Trim loads](../reports/trim-loads.json) | 13 | 104 |
| [Trim exchange](../reports/trim-exchange.json) | 7 | 56 |
| [First nominations](../reports/four-cuts.json) | 11 | 88 |
| **Total** | **88** | **704** |

The forecaster reads total mass, nominal torque and eight estimates of twist. For the new wheels each estimate starts with the corresponding measured twist on Move 42 and scales it by the ratio of parent to child spring stiffness in that direction. These estimates incorporate all the cuts together. The older studies used their own calibrations. Keeping their recorded estimates respects what was known when each wheel was proposed.

The 88 training examples include repeated levels on one gear. The 196 new drawings reuse the same parent and often share carbon paths with a training drawing. This tests transfer within a family. The 1,568 answers do not constitute independent evidence of behavior on arbitrary machines.

## What changes during self-play?

1. **Start with a spring estimate.** Use the signed distance from the nearer edge of the permitted band in millidegrees, limited to ±6. A positive value means the estimate sits inside the band. Convert this distance into a probability with a logistic curve.
2. **Teach two players.** Train one adapter to adjust those probabilities toward the measured outcomes. Train a separate inspector to favor the loads on which the initial curve made large errors.
3. **Play against each other.** Half the weight is uniform across the eight signs. The inspector allocates the other half to the signs it wants to question. It earns the forecaster’s squared error. The forecaster minimizes the same cost. Both pay a penalty for moving too far from their own supervised distributions.
4. **Keep the controls.** Train an equal-length branch against the frozen supervised opponents. Compare with the initial curve, the hard twist limit, the historical frequency, a fitted logistic model, the unchanged GPT-OSS model and both supervised players. Three seeds and four cyclic presentations per case give one mean probability per physical sign.

The experiment predicts static test outcomes. It cannot establish that a gear will start, run efficiently, survive heating or be possible to fabricate.
