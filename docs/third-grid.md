# Do the chosen rims still win at a third time step?

A wheel can start at one brake and fail at another. Even for one brake, a different integration step can change which starts work. [Brake Steps](brake-steps.md) adds a 1 fs trial to the 81 Uniform starts that already passed on the two original grids, plus individual cases with conflicting results. Here we will fill the remaining cells as well, for Uniform and every design selected by [Two Cuts](five-brake-design.md#test-motion-directly) and [Eight Moves](eight-moves.md#let-each-method-search-among-its-own-designs).

We set the [protocol](../configs/third-grid.json) before seeing the held-out five-brake results for Two Cuts or any completed design from Eight Moves. It applies to the engineering proposals. It leaves the scores of both blind tests intact.

## Keep the choices fixed

| Entry | Selection |
| --- | --- |
| Uniform | The 16-tooth wheel with cut 0 repeated at every site |
| Learned | The self-play team's single proposal for a change to Uniform |
| Search | The result of screening the double changes and refining the top 24 |
| Whole rim, self-play | The team’s best measured final wheel among 120 Eight Moves paths |
| Whole rim, local | The same selection rule applied to the local baseline’s 120 paths |

The **primary** question concerns Learned against Uniform. Keep the other three comparisons separate because they use a simulator to select the proposal. Record every entry, including a return to Uniform or two entries that select the same wheel. Reuse exact duplicates. A rotation counts as a new wheel. Keep a missing nominee visible.

## A complete test at 1 fs

Keep the same carbon coordinates, shaft and angular settings, two drives, directions and initial velocities. Each drawing has 128 starts. For each start, measure the response at 650, 787.5, 925, 1,062.5 and 1,200 pN nm. Use the original checks on seating, contact, motion and charged input. Read the measured 5 and 1.25 fs results from the two direct tests. Reuse records at 1 fs from Brake Steps wherever the full launch key matches. Run all missing 1 fs trials twice on the Spark, reversing the order on the second traversal. Check every recorded field. Each launch contributes once.

Record the eight possible pass patterns from 000 to 111 in order of decreasing step size. Do this both for individual brakes and for complete five-brake starts. The complete 1 fs grid also captures a start that failed at both previous step sizes and now passes. It still fails the joint requirement.

## What counts as an improvement?

1. Pass the [original joint comparison](five-brake-design.md#test-motion-directly) with Uniform.
2. Have more starts passing all five brakes at 1 fs.
3. Have more starts passing **all fifteen trials**, counting the same start across brakes and grids.
4. Restrict the comparison to starts passing all fifteen trials on both wheels. At each step size, divide total useful work at uniform speed by total charged supply across these starts and all five brakes. Improve this ratio at all three step sizes, using unrounded direct measurements. With no starts in common the drawing cannot qualify.

Report the gains and losses of individual starts and the work breakdown by drive and brake. The three calculations use the same contact law and rigid gears. Agreement can strengthen a choice under this model. It cannot establish convergence or flexible operation.

## Reproduce the comparison

Set up the original contact kernels from [the checkout](../AGENTS.md#checks). The [control](../src/nanollm/workshop/third_grid.py) traced all 1,280 original Uniform launches, including failures. It reproduced the raw results for a prescribed-speed start at 5 fs and a torque start at 1.25 fs in separate new integrations. These checks run before selecting any candidate.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tool=scripts/workshop/third_grid.py
python "$tool" control
```

For a fresh plan, supply the SHA-256 digests of `reports/brake-finals.json`, `reports/eight-finals.json` and `reports/brake-steps.json` as `TWO`, `EIGHT` and `STEPS` respectively. Save the plan before starting any new launch.

```sh
for phase in plan review
do
    python "$tool" "$phase" --two "$TWO" --eight "$EIGHT" --steps "$STEPS" || exit 1
done
```

Set `PLAN` to the digest of `reports/third-grid-plan.json`. For a new run start with empty output paths and the following commands. A repeat on the same Spark checks order and reproducibility on that machine.

```sh
for phase in measure repeat record verify
do
    python "$tool" "$phase" --plan "$PLAN" --workers 10 || exit 1
done
```

With a published result, use `python "$tool" check --plan "$PLAN"` to recalculate the grades from the saved observations. In each new row the key contains the drawing, start index, load index and step. The prior launches remain in their original files. The [scorer](../src/atompile/third_grid.py) rejects a missing cell or a duplicated launch.

[Flexible Finals](flexible-finals.md) takes the same nominations through a separate test of the deformed gears under load. Its stationary torque checks remain separate from the motion scores.

## Inspect a finalist in AtomPile

The [Finalist Starts reader](../src/atompile/finalist_starts.py) is ready. The archive follows the complete 1 fs measurements.

To compare starts without downloading the raw trajectories, use the [table downloader](data.md) from a checkout with the hub dependencies installed.

```sh
python scripts/download_tables.py finalist-starts --table coverage recorded --limit-mb 5
```

```python
from collections import Counter
from atompile import finalist_starts as fs

db = fs.evidence()
for role in fs.NAMES:
    rows = list(fs.matched(db, role))
    print(role, sum(r["before"] for r in rows), sum(r["passed"] for r in rows))
    print(Counter(r["pattern"] for r in rows))
```

The string `110` means a start passed all five brakes at 5 and 1.25 fs, then failed at one or more brakes at 1 fs. Each of the three integers in `masks` gives one bit per load, beginning with the lowest bit for 650 pN nm. The integer `prior_mask` identifies the 1 fs records reused from Brake Steps.

After downloading the complete [experiment](data.md) with `python scripts/download_experiments.py finalist-starts`, try an individual launch and rebuild the comparison on CPU.

```python
from atompile import finalist_starts as fs

db = fs.evidence()
for t in fs.inspect(db, "league", 127):
    print(t["step_fs"], t["brake_pN_nm"], t["status"], t["passed"], t["source"])
print(fs.replay(db))
```

The three time steps probe sensitivity to the numerical method. Five brake settings on one start are related observations. Count the start once for a given design. In a combined archive, the first 6,400 launches and 421 prior refinements already appear in earlier studies.

## Two later search nominations

The [Rim Survey extension](rim-survey.md#which-search-results-earn-a-third-time-step) uses the same test for a different pair of search results. It requires each nomination to pass its original joint rule before spending compute on the extra 640 launches. This leaves the five entries above unchanged.

## Which launches remain?

Five distinct drawings made the [final list](../reports/third-grid-plan.json). The two earlier panels agreed on 81 passing starts for Uniform, 73 for Learned, 80 for Search, 80 for whole-rim self-play and 75 for the local rule. We recovered 421 matching 1 fs launches on Uniform. The remaining 2,779 launches complete all five loads on all 128 starts for all five candidates. We will run each missing launch twice in opposite orders and require the same trajectory summary.

In the [separate load test](flexible-finals.md#could-the-flexible-model-hold-the-same-poses), Search retained all 32 usable Uniform poses, while the learned two-cut wheel retained 30 and the complete self-play rim retained 29.
