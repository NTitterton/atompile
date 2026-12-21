
# Can a second player learn where a gear pair will fail?

The earlier [placement league](full-turns.md) pits two designers against each other. Short training improved mean delivery for the GPT-OSS output adapter but left just one validation choice that passed all 36 conditions. This experiment gives the second player a different job. **See the proposed mount and choose a physical test that might break it.** A designer facing this player might learn to avoid fragile proposals. The same mechanism might also spend most of its time on unavoidable failures.

## How the two players learn

1. Restore one supervised [coordinate policy](full-turns.md#what-if-each-code-is-converted-to-a-physical-position). It assigns a probability to each of 75 legal mounts. The spatial policy reads the last GPT-OSS state and geometry. The geometry control sees the same printed information without that state.
2. Sample a mount and two conditions for that mount. One condition is always drawn uniformly. The tester chooses the other. During short training there are 36 combinations of spacing, axial offset, load and speed. During full-turn training it chooses nominal, near, far or reverse.
3. Score a successful run by the fraction of supplied work delivered to the load. Give failures zero. The designer receives the average of its two readings. The tester receives the uniform reading minus the reading it chose. The uniform reading is independent of its choice, so it serves as a baseline.
4. Use 16 independent proposals per request. Update each player from the same batch. Neither sees the other's gradient. The supervised policy anchors the designer. Both learned testers are penalized for departing from a uniform distribution. At deployment remove the tester entirely.

The [registered comparison](../configs/stress-play.json) uses four testers, the same 4,800 self-play requests and the same proposal budget in each arm.

| Tester | Information at decision time | What the comparison tests |
| --- | --- | --- |
| Uniform | Number of conditions | What two ordinary samples teach |
| Global | One learned distribution shared across every request and placement | Whether some conditions are harder throughout |
| Conditional | Request features and the sampled mount's physical coordinates | Whether a different test is useful for different mounts |
| Oracle | All recorded conditions of this move in training | What a perfect worst-case test would teach |

The oracle uses privileged measurements. Its designer optimizes the average of mean and minimum credit in expectation. This need not maximize delivery or the chance of a complete pass on an unseen mesh. The two sampled outcomes can also agree. A failed stress proposal and a failed reference carry no advantage for the tester.

## What would count as improvement?

Freeze all first choices after eight epochs for each of three seeds and for their ensemble. No selection by validation results. The primary comparison is the spatial designer trained on **full turns**, conditional versus uniform. On the [336 reserved requests](full-turns.md#what-remains-reserved), count successes on all four conditions and compare average delivery with zeros for failure. Require a positive lower endpoint on both paired 90% intervals to describe a joint gain. Also compare delivered work on common passes. A change in success rate alone can change the average credit.

Report the reference controls, per-seed variation, an equal-cell sensitivity check and the larger 960-request panel separately. New mounting requests can share trajectories with earlier ones. The study measures how well the policies select placements on this grid. The simulator uses rigid rotors at a prescribed drive rate. The tests do not establish a fabrication tolerance.

## Did the tester find the weak conditions?

**Yes, on the short validation panel.** For a fixed comparison, give every tester the supervised designer's placement. Among the spatial designer's 384 proposals, 362 passed some of the 36 conditions and failed others. For geometry the corresponding number was 352. The first two columns below measure the probability of selecting a failing test on these mixed cases. We averaged the exact probabilities, so there is no noise from drawing a test at evaluation. The final two columns include every request.

| Tester | Find a spatial failure | Find a geometry failure | Spatial credit under that test | Geometry credit under that test |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 54.9% | 50.9% | 33.26% | 38.42% |
| Global | 55.5% | 51.5% | 31.40% | 36.19% |
| Conditional | **76.1%** | **68.0%** | 12.55% | 19.44% |
| Oracle | 100% | 100% | 1.04% | 3.58% |

The global tester put more weight on tests that often cause failures. Giving the tester the proposed mount and brief helped it find failures that the same distribution across all mounts rarely exposed. This check measures the ability to **find failures in a fixed policy**.

## Did the designers learn to avoid them?

The designers learned from the sampled challenges above. At validation, take away the tester, choose one placement from the ensemble, then grade that placement on **all 36 conditions**. Compare the 384 results with [the supervised baselines](full-turns.md#did-physical-coordinates-help-on-the-short-validation-panel).

| Training opponent | Spatial delivery | Pass all | Geometry delivery | Pass all |
| --- | ---: | ---: | ---: | ---: |
| Supervision only | 33.26% | 8 | 38.42% | 26 |
| Uniform | 33.96% | 4 | 37.51% | 21 |
| Global | 33.67% | 4 | 36.86% | 18 |
| Conditional | 34.03% | 7 | 38.60% | 27 |
| Oracle | 33.95% | 9 | 38.46% | 22 |

On these short tests the spatial designer trained against the conditional tester beat uniform training by three complete passes, but still trailed its supervised starting point by one. The geometry control led on both measures with a conditional opponent. Its advantage over supervision alone was one complete pass and 0.19 percentage point of delivery. These are secondary results. The registered primary comparison needs the longer integrations.

[Training records](../reports/stress-short-fits.json) · [Validation diagnostics](../reports/stress-short.json) · [Frozen choices](../reports/stress-short-choices.csv.gz)

The Mac trained the 24 continuations from the Spark's supervised weights. The two hosts independently recovered the same 43,008 choices. For a fresh run with the [coordinate training files](full-turns.md#use-the-coordinate-policies-without-torch) available, use the following. The last command checks the decisions before reading any test grade.

```sh
python scripts/stress_fit.py short
python scripts/stress_choices.py short
python scripts/stress_results.py --check-only short
```
