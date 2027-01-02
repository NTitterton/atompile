# Does the lead survive a third time step?

At one brake setting, Cold started on 120 of 128 trials. Across five brakes it kept 78 starts. Uniform kept 81. Both counts required a pass at 5 fs and 1.25 fs on each brake. Those two time steps gave different answers on 195 of the 5,120 matched cases in [Brake Tolerance](cold-loads.md#replay-all-eight-wheels).

## Fix the extra measurements

The [protocol](../configs/brake-steps.json) sets two questions before the additional direct runs.

**Primary.** Does Uniform still have more complete starts than Cold after adding a 1 fs step? Each start must now pass 15 tests, five settings at each of three steps. The 81 Uniform and 78 Cold starts that passed the original ten tests require **795** trials. A start that already failed cannot meet the stricter requirement. This determines the full intersection on both wheels without estimating the 1 fs pass rate alone.

**Disagreements.** For each of the 195 individual trials where the original decisions differed, run the same start at 2.5 and 1 fs. This adds **390** launches across eight wheels. Count how often the new 1 fs decision matches 1.25 fs. Record each four-bit sequence in the order 5, 2.5, 1.25 and 1 fs, with one for a pass. If the answer changes more than once, the first apparent improvement under refinement may not persist. No disputed trial is a member of the primary sample.

Both questions use the [same motor, brake and mounting](cut-loads.md#keep-the-starts-matched), the original 80 eV energy ceiling and the direct pair-contact kernel. The smallest step is the lower end of the existing duty interface. The primary comparison only uses 1 fs as its extra step. We never add a 2.5 fs requirement for the leading two wheels. These checks measure sensitivity to the numerical settings. A smaller time step alone cannot prove convergence. The additional trials cannot rank all eight wheels separately at 1 fs.

## Uniform kept its three-start lead

**Uniform kept 79 starts and Cold kept 76.** Of the 128 starts on each gear, 67 still worked on both gears, 12 on Uniform alone and nine on Cold alone. Adding the 1 fs requirement cost two starts per wheel. Uniform lost starts 20 and 30. Cold lost 92 and 125. All four losses came at the **lightest** brake, 650 pN nm, on the late speed check under torque. None came at the heaviest load.

For 142 of 195 disputed cases (72.8%) the two finest steps agreed. The other 53 changed grade twice. These cases were selected because 5 and 1.25 fs disagreed. This fraction applies to that subset only.

| Grades at 5, 2.5, 1.25 and 1 fs | Cases | Changes of grade |
| --- | ---: | ---: |
| 0111 | 57 | 1 |
| 1000 | 36 | 1 |
| 0011 | 25 | 1 |
| 1100 | 24 | 1 |
| 0010 | 18 | 2 |
| 1001 | 12 | 2 |
| 1101 | 12 | 2 |
| 0110 | 11 | 2 |

All 1,185 new launches completed. Each traversal took 724,311,000 integration steps. The two orders matched on the Spark. An independent count from the earlier 10,240 launches and the [new records](../reports/brake-steps.json.gz) recovered the selections and every pattern in the [decision report](../reports/brake-steps.json). A complete integration can still fail a mechanical limit.

## Reproduce the selection

The [selector](../src/atompile/brake_steps.py) uses the original pass masks. The [driver](../src/nanollm/workshop/brake_steps.py) reconstructs the 10,240 source launches, compares the drawing and native kernel identities and runs two traversals of the fixed 1,185 trials in opposite order. Each recording must match its repeat. The control first checks two original starts at both historical step sizes, including Cold at opening 0 under reverse torque while moving.

Use the [project build](../AGENTS.md#checks) and the existing reports. The archive digest identifies the original study. The required measurements are available in the checkout. Run `record` only with new output paths. Once both reports are present use `check` to rescore them without running the native solver.

```sh
export PYTHONPATH=src
file=scripts/workshop/brake_steps.py
reference=93383cb73851476594d0b3d1d140bdb7841bc73bb939696ae0ecd996a3d9b1fd
python "$file" control --reference "$reference"
python "$file" measure --reference "$reference" --workers 4
python "$file" repeat --reference "$reference" --workers 4
python "$file" record --reference "$reference"
python "$file" verify --reference "$reference"
python "$file" check --reference "$reference"
```

The [Contact Checks reader](contact-checks.md) groups measurements for the same wheel, start and brake across time steps. It preserves the selection rules for all three studies.

A [separate comparison](third-grid.md) will fill the remaining 1 fs trials for Uniform and the Two Cuts and Eight Moves nominees. A matching launch here counts only once there.
