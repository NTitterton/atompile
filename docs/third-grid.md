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
