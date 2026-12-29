# Can the same atoms carry torque better around the rim?

Imagine pushing on a tooth at one position, then trying the next one. A springy spoke may make one sector noticeably weaker than its neighbors. A change that helps the whole gear under a uniform twist could make that weak spot worse.

**Sectors** asks a designer to trade material across the gear. A tester picks the place to push. An exchange has to improve local stiffness by at least **0.2%** to pass there. To earn full credit, it has to work all the way around. An edit can remove an internal strut, close part of a hole or add a connection on the opposite side. Neither side is told to favor straight spokes or organic shapes.

The [rules](../configs/sectors.json) use the carbon spring network. There are no moving teeth or atomistic energies in the score. The study tests whether a model can select useful edits on new shapes. Generating arbitrary atomic coordinates, predicting a real torque rating and transferring to another lattice are separate problems.

## What can the model change?

Start with a partly hollowed H16 from an earlier design search. Each option exchanges two chains of 2 to 10 carbon sites under the [material exchange rules](material-swaps.md#what-can-move). Rebuild every hydrogen cap and require a connected graph, balance, clearance, a legal inverse and identical counts of carbons, hydrogens and carbon bonds. The hub and working surface stay intact.

Each of the six letters stands for a different edit on **this drawing**. The letters have no fixed meaning across prompts. Both players see the same measurements of where each chain is, how long it is and how the edit might affect the response to a full-rim twist. Those estimates come from the parent alone, with a small solve on the added chain. We measure the actual response of every alternative for training or grading. No player gets to try one before choosing.

1. Order proposals by their [local estimate](material-swaps.md#which-moves-go-first). Give the best proposal for each different restored chain priority. Break ties with a seeded shuffle. Take the first three legal proposals.
2. Draw three more in pseudorandom order without replacement, skipping already examined and invalid proposals. Shuffle the six letters with a separate key. Keep a record of rejection counts. Disclose any drawing that has fewer than six legal choices.
3. The designer chooses a letter and the tester chooses a sector at the same time. The designer earns half a point if the chosen sector passes and half a point if every sector passes. The tester gets the negative. With a uniform tester the expected score equals half the fraction passing plus half the all-pass indicator.

## Which shapes go to each player?

Use the [drawing histories](../src/nanollm/workshop/body_archive.py) from the first 2,560 opening proposals and the subsequent 3,072 site edits. Resolve all 1,465 eligible entries back to their actual carbon sites. Exclude the ten finalists measured in [the first load exercise](compliance.md). Keep the first occurrence of each remaining drawing. This leaves **996 ellipse designs for training** and **440 site-by-site designs for evaluation**, before checking menus.

The [generator](../src/nanollm/workshop/sector_inputs.py) excludes any child that matches an eligible parent or finalist. It makes the training menus first. Evaluation options cannot match a training drawing or reuse a complete training exchange in either direction. The individual chains and much of the material will still overlap. Every example starts from the same tooth-edited H16 stock.

All of this is public practice. Before fixing the plan we checked move counts, examined full-rim estimates on twelve parents in each group and tried two samplers on 25 ellipse parents. Those pilots showed that many random edits have almost no effect, and some highly rated edits have very different effects around the rim. They informed the mix of random and highly rated edits and the choice of threshold.

## How is one sector measured?

Use the [same uncalibrated network](body-response.md#what-the-score-means) of first and second carbon neighbors, with relative weights 1 and ¼. Fix the carbons within 10 Å of the axis. Let every other carbon move, **including the rim**. Use eight 45° sectors numbered 0 to 7, counterclockwise from the positive x axis, including the lower boundary and excluding the upper one.

For one sector take the sites at radius at least 40 Å. At each of these sites apply a force

$$
f_i = \frac{(-y_i,x_i,0)}{\sum_{j\text{ in sector}}(x_j^2+y_j^2)}.
$$

The total torque about z is one in network units. A single sector also produces a sideways force. The hub carries the reaction. With the other loads set to zero, solve $H u = f$ on the free coordinates for the Hessian $H$ of the spring energy. The effective stiffness is $K=1/(f^T u)$. The linear response scales with the load, so these results describe infinitesimal changes.

Compare the edited and original stiffness **in each sector** by the relative change $K_{edit}/K_{parent}-1$. We check free-site balance, hub support in all directions, the energy identity and reciprocal work between load cases. A dense toy calculation checks the [sparse solver](../src/nanollm/workshop/sectors.py). Turning the reference by 90° must permute its answers by two sectors. The [bound for a rigid rim](body-limit.md) uses different boundary conditions.

## What would count as learning?

Use the [Shims training method](../configs/shims.json) on GPT-OSS-120B with three seeds. Each gets four supervised passes, then six passes in each of two branches. One branch trains against a uniform tester. The other learns both players simultaneously from the exact six-by-eight reward matrix. Use the last checkpoint each time.

Publish the menus and the rules before running the full training response calculation. Publish the fitted players' digests, all test choices and their logits **before** measuring any evaluation response. Repeat the measurements on the Spark in a second process. Keep numerical failures visible.

The primary score is the average paired difference between self-play and supervision across evaluation drawings. Average the three fitting seeds within each drawing first. Show each search and each fitting seed separately. Closely related shapes share a history, so we describe this finite panel without treating hundreds of drawings as independent samples of new machines.

Compare to the unmodified base, the uniform-tester branch, random choice, a fixed letter, the cheap full-rim estimates, a fitted numerical rule and hindsight. Check the worst and average stiffness changes too. Keeping the starting design always gives zero improvement and zero pass credit.

- Turn all the sector boundaries by 22.5° and repeat the analysis on the same selected edits. Repeat both orientations at thresholds of 0.05% and 0.5%.
- Move the last three options to the front and reassign the letters. Query again, undo the permutation and check whether the designer still chooses the same sites. Keep these decisions separate from the main score.
- Compare a tester's ability to find a failing sector against uniform selection on its partner’s chosen edit.

## Make the menus

Starting from the checkout and its pinned source drawings, regenerate the menus on a CPU. The first command writes the choices and counts, the second repeats the search, and the last checks the recorded split without a new search. To keep an existing release, use `--report` and `--moves` with two fresh paths for all three commands.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/sector_menus.py --workers 2 --record
python scripts/workshop/sector_menus.py --workers 2 --verify
python scripts/workshop/sector_menus.py --check
```

## How many edits are there?

Every candidate supplied a full menu. The [inventory](../reports/sector-menus.json) and [all carbon exchanges](../reports/sector-menus.json.gz) repeated on the Spark. Each menu uses six distinct drawings. A few different parents independently arrived at the same child within a split. There are no parent or child drawings or complete exchanges in common between the splits.

| Group | Parents | Potential trades | Offered trades | Distinct child drawings | Distinct trades ignoring direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 996 | 683,962 | 5,976 | 5,975 | 4,588 |
| Test | 440 | 309,393 | 2,640 | 2,638 | 1,389 |

The generator stopped as soon as it had six options. Among the proposals it actually checked, 6,178 failed balance, 215 failed cap clearance, 12 disconnected the remaining structure and two produced familiar drawings. On the evaluation side it also skipped 32 exchanges already used for training. Of the 8,616 offers, 5,902 exchange chains of eight carbons.

The six evaluation groups are highly unequal. In seed order 240317 to 240319 the fixed maps contribute 98, 87 and 53 parents. The updated maps contribute 5, 75 and 122. We will show those counts with the group results.
