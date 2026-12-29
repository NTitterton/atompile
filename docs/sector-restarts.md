# Would the edit still win after a different relaxation?

[Two unloaded states](sector-flex.md#can-the-same-gear-settle-into-two-states) of the same reference gear differed by over 2% in their response to a force on one arc. An edit that increases stiffness by 0.2% is supposed to count as a success. A paired comparison could cancel much of the variation if the original and changed gear settle in much the same way. We can check that directly.

The [comparison](../configs/sector-restarts.json) uses one edit per parent, the **first letter A** in the original shuffled order on all six [preselected menus](sector-flex.md#which-shapes-and-loads). Keep both opposing arcs. We know which letters the trained players chose, and that many decisions changed on reordering. The selection does not use any score. We fixed it before grading the Sectors spring evaluation or starting the 42-drawing load experiment.

## How many improvements survive?

For each of the twelve comparisons, measure the change relative to the corresponding parent at both 500 and 1,000 pN nm. Do it twice on the **same atoms**, with two routes to the initial relaxed shape.

- Use the direct projected-metric results of the original panel for one route.
- For the other, relax the unloaded drawing with the simple graph metric, then finish the unloaded state with the projected metric. Use that finished state as the zero for all eight signed force probes. Keep the intermediate state and any convergence issues visible.

Count an improvement that reaches **0.2% on all four comparisons**. Show changes from pass to miss, miss to pass, mixed results and unavailable cases. Also show how much the absolute stiffness of each gear moved, so we can tell whether the paired differences are more stable. This test describes twelve related comparisons. Neither route measures the distribution of states at finite temperature.
