# Can a designer find the pair without knowing where to look?

[Try the five-column problem](../examples/assembly/tooth-puzzle.md) before reading the result. The numbers come from the original training measurements. The question needs only arithmetic. There is a unique passing answer.

## Start with the entire rim available

In [Fixed Rim](fixed-rim.md#could-a-designer-find-the-five-edits-one-at-a-time), we already knew the optimal drawing when we studied its five changes. That could have hidden an easier path involving other teeth. We opened **every tooth and every cut** at the same mass, on the same 2,432 training settings. At any step a repair can undo an earlier edit.

Start with cut 0 everywhere. Try changing one tooth to any of its three alternatives. Also try every pair with any of the nine ways to choose two new cuts. Check the same center limit for each. Initially all 1,128 proposals qualify.

| Change | Alternatives | Strict improvements | Ties |
| --- | ---: | ---: | ---: |
| One tooth | 48 | 0 | 0 |
| Two teeth at most three steps apart | 432 | 0 | 0 |
| Two teeth at least four steps apart | 648 | 1 | 0 |

The sole improvement changes teeth **11 and 15 to cut 3**. Worst squared torque error falls from 46,586.63 to 46,577.51 (pN nm)². A fall of only 0.020% is enough to open a path to a much better repair on this grid.

## How could single measurements reveal a pair?

The stationary contact calculation depends on at most four consecutive teeth at any one angle. Its [measurement table](pattern-tables.md#read-a-panel) identifies the possible contacts. When two teeth are at least four steps apart around the ring, the two changes never enter the same angular calculation. At each angle at least one of the two single changes leaves the reading untouched. The same is true of the squared error, including any charge for a missed pose or a clipped reading.

For a particular placement and signed load, take the cost with only change A and add the cost with only change B. Subtract the unchanged cost once. The result is the cost of making both changes. **Only now take the worst setting.** Adding changes in the two maxima can fail even when no contact window contains both teeth.

[Separate](tooth-combinations.md#how-much-do-combinations-matter) used this identity to minimize **mean** cost on one request, considering only the best individual cut at each tooth. Here all three replacements are available at every position. We minimize the **worst** cost over every load and installation, then repeat from the chosen gear.

This argument assumes the same rigid interiors, coordinate frame and contact cutoff. A global balance rejection must still be checked separately. Neither the proof nor the additive rule applies to flexible deformation. In the initial neighborhood the identity held for all 648 distant pairs. It failed at one or more settings for 224 of the 432 closer pairs.

## What happens if the designer keeps going?

Give each rule the same starting gear. Take the best strict improvement with ties broken by the lowest physical word. Stop when no permitted move helps. The middle rule gets 49 measured drawings around the current gear per step. It infers the scores of all 648 separated pairs from those measurements. The last rule knows every pair score.

| Feedback available in each step | Unique drawings queried | Accepted moves | Final worst cost |
| --- | ---: | --- | ---: |
| Measured singles, single moves only | 49 | None | 46,586.63 |
| Measured singles, single or separated moves | 229 | 11 and 15, then 12, then 13, then 0 | **45,470.38** |
| Measured singles and all pairs | 4,126 | 11 and 15, then 12 and 13, then 0 | **45,470.38** |

Both pair rules reached the same word `3000000000033303` as [the exact full search](fixed-rim.md#how-can-we-check-the-worst-case). The middle rule used about 18 times fewer distinct drawing evaluations than measuring every pair on each step. These counts include checking that no better move remains. They count full-grid queries with identical words reused. The full test of the rules used more evaluations than any individual policy. All queries came from a precomputed table.

This is a post hoc comparison on **one** search. The exact result motivated the move rule. The study does not establish that every gear has such a path or that the first improvement survives another grid.

## Check the practice problem

For each setting, subtract the cost of the starting gear at that setting from its global worst cost to get the initial margin. A positive edit cost uses up some of that margin. A negative cost restores margin. Round each margin and each edit cost to the nearest integer, breaking ties upward. The total rounding error cannot exceed 1.5 units for two changes.

Retain the starting gear's worst setting and the passing pair's tightest constraint on the rounded grid. Then repeatedly add the setting which excludes the most remaining wrong answers, breaking ties by the lowest index. Remove redundant additions in reverse order. Require every wrong answer to miss by at least two units somewhere and the passing answer to have at least two units left everywhere. This makes five columns sufficient for the question. The choice of columns used knowledge of the answer, so this is practice material.

| Setting | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training site | 0 | 8 | 21 | 38 | 49 |
| Original margin | 495 | 699 | 0 | 818 | 2,445 |
| Cost change at tooth 11 | +584 | +137 | −1,721 | −2,134 | +2,993 |
| Cost change at tooth 15 | −98 | −494 | +391 | −363 | −1,670 |
| Margin with both | **9** | 1,056 | 1,330 | 3,315 | 1,122 |

The answer is `0000000000030003` with minimum displayed margin **9**. All five settings use −1,150 pN nm. The best incorrect margin is −20. The unrounded improvement on all 2,432 settings is 9.122421 (pN nm)². Keep the search over all 1,080 pairs distinct from the puzzle, which only permits pairs for which the single effects add exactly.

## Reproduce the comparison

The [small question](../reports/distant-teeth-practice.json) contains the margins, measurement settings and individual costs relative to the starting gear. With the [reader dependencies](data.md#install-just-the-reader), try this from a source checkout.

```python
import json
from pathlib import Path
from atompile import distant_teeth

question = json.loads(Path("reports/distant-teeth-practice.json").read_bytes())
print(distant_teeth.solve(question["table"]))
```

The [results](../reports/distant-teeth.json) include the three trajectories and every neighborhood count. The [compressed probes](../reports/distant-teeth.json.gz) give all 49 cost vectors at each visited drawing, plus the largest cost and first worst index of every neighbor. The first item is the current drawing. The following 48 and 1,080 are ordered by [tooth indices, then replacement digits](../src/atompile/distant_teeth.py). A vector index is 38 times the training site plus the zero-based signed load index. Divide costs by 256,000,000 for (pN nm)².

The first command checks the compact report and decisions. For the second, download [Whole Pattern](pattern-tables.md#try-a-round). The original pass summed the four-tooth windows. The repeat reconstructed every angular cost by indexing the signed readings separately. Across the five distinct neighborhoods this covered 3,514,531,840 lookups with reuse between drawings. These are repeated reads of existing measurements. Use `--record` in a checkout without the two reports, compressed probes and question text to make a fresh copy before verifying it.

```sh
python scripts/workshop/distant_teeth.py --check
python scripts/workshop/distant_teeth.py --archive artifacts/experiments/whole-pattern --verify
```
