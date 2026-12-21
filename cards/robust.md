# AtomPile Robust Placements

Given a nanotube bearing or a pair of gears, choose one three-digit placement that meets the limits across **all conditions** in the short simulator test. This experimental training set is a derivative of AtomPile Machines v1. It shares the original training requests and changes the target. It was created after the seven v1 adapters were trained.

## Choose one view

- **supervised** gives one response per solvable request. Among placements meeting every condition, the target maximizes 25% nominal utility, 25% average utility and 50% worst utility. Exact ties go to the first legal code in the menu. Keep leading zeros in the response.
- **contrasts** pairs a choice that passes every condition with the nominal teacher's choice when it fails under at least one disturbance. Both pass at the nominal setting. These are deliberately constructed comparisons. They do not represent observed wins in a self-play league.
- **grids** gives all measured rewards and feasibility flags for every training request, including those where every legal choice failed. The `robust_target` is null on those requests. The `nominal_target` preserves the old choice. Neither the score table nor any target belongs in the input to the model.

All three views use the same ID for the same prompt. Substitute the new labels for the corresponding v1 placement targets. Simply concatenating the two would give conflicting answers. The solved subset changes the mix of geometries and tasks. For example, the training S8–S16 drives have no all-condition solution on the placement grid. A failed search on this grid says nothing conclusive about designs outside it.

## Load a training example

```python
from datasets import load_dataset
import numpy as np

root = "./robust"
row = next(iter(load_dataset(root, name="grids", split="train", streaming=True)))
codes = row["legal_codes"]
n = row["conditions"]
values = np.asarray(row["values"]).reshape(len(codes), n)
passes = [mask.bit_count() for mask in row["pass_masks"]]
utility = 0.25 * values[:, row["nominal_column"]] + 0.25 * values.mean(1) + 0.5 * values.min(1)
for code, hits, score in zip(codes, passes, utility):
    print(code, hits, n, score)
```

The scores are stored as float32 in action-major order. Training labels use the original double precision before rounding. Bit `j` of an action's mask is one if it passes condition `j`. For example, `(mask >> j) & 1` reads that flag. Use the [condition lists](provenance/labels.json) with the parsed `details` JSON.

- Bearing tests combine positive axial drift with the stated overload, giving four conditions.
- The static gear test varies spacing, axial offset and signed load over a 3 × 3 × 3 grid. Multiply the two displacement signs by the respective error tolerances. Load offsets index the signed load list from the nominal entry.
- The moving test varies spacing, axial offset, load and time per pitch over a 3 × 3 × 2 × 2 grid. An offset of one for load selects the next entry in the load list. A pitch toggle of one exchanges 18 and 54 ps per pitch. Each motion covers two pitches with a warm start.

Read `supervised` for prompt and completion messages, or `contrasts` for prompt, chosen and rejected messages. The unchanged prompts specify the physical operating limits. For a new model, report performance on the separate validation and test requests from AtomPile Machines. Do not split these overlapping views at random.

## Provenance and limits

Derived solely from training measurements and reference parts in the private AtomPile Machines snapshot with manifest SHA-256 `{{PARENT}}`. The [label receipt](provenance/labels.json) identifies all input tables. The general catalog and object list provide attribution for the broader collection. Preserve the [Diamond Machine Parts notice](provenance/Diamond_Machine_Parts.LICENSE) for Tom Moore's gears. Check redistribution terms before any public release.

A static pass is a geometric and force screen. Moving gears use a short rigid-body simulation. Neither proves extended operation, synthesizability, physical efficiency or hardware reliability.

## Configurations

{{COUNTS}}
