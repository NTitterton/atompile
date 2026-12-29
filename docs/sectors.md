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

Compare the edited and original stiffness **in each sector** by the relative change $K_{edit}/K_{parent}-1$. We check free-site balance, hub support in all directions, the energy identity and reciprocal work between load cases. A dense toy calculation checks the [sparse solver](../src/nanollm/workshop/sectors.py). Turning the reference by 90° must permute its answers by two sectors. The [bound for a rigid rim](body-limit.md) uses different boundary conditions. A [separate check on 42 drawings](sector-flex.md) will apply the same sector loads to flexible, atomistic gears.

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

## What does the model actually see?

The [observation](../src/atompile/sectors.py) gives the total pair mass rounded to Da and the whole-rim spring score times 1,000 rounded to an integer. Each of six rows then describes an edit.

| Field | Meaning |
| --- | --- |
| First | Number of carbons traded in each direction |
| Next three | Azimuth in degrees, cylindrical radius and height of the center of sites to remove |
| Next three | The same quantities for sites to restore |
| Final three | Estimated loss, gain and difference in parts per million of the starting whole-rim score |

Radius and height use tenths of an Å. Each center is the average of the corresponding three-dimensional site coordinates. Round gain and loss separately before taking the difference. The observations omit the search method, menu generation order, carbon indices, test scores and which proposals were highly ranked.

The numerical controls use the same observations. Besides the first letter, largest gain, smallest loss and largest difference, we fit a ridge regression. The features include both chains' locations, the angular separation, lengths, losses and gains, their logs and interactions. Center the features and target scores within each menu, divide each feature by its training standard deviation where nonzero and penalize the sum of squared coefficients with weight one. Choose the maximum fitted value after rounding to ten decimal places.

All 996 training questions and both sets of 440 evaluation questions were distinct after formatting. We checked that each of the 14 legal continuations is one token at the assistant boundary. With the pinned GPT-OSS tokenizer, training uses 338,945 tokens with a maximum of 349 per question.

## How do we check a highly flexible drawing?

On the first training run, a drawing in the `opening.0476` training case failed the work identity. Its uncorrected force residual was below $6\times10^{-12}$ but the maximum absolute work discrepancy was $1.77\times10^{-8}$, above the $10^{-9}$ limit.

We stopped and added one residual correction for **every** solution. If $D$ maps free displacements to weighted extensions and $u$ is the first solution, solve $H\,\delta=f-D^T(Du)$ and add $\delta$ to $u$. This uses the original sparse factors. On the problem drawing the work discrepancy dropped below $3\times10^{-13}$. We restarted the training measurements using the original menus. The record retains both work discrepancies, the final checks and all sector stiffnesses. No limits or scoring thresholds changed.

The [measurement script](../scripts/workshop/sectors.py) accepts a separate commitment per split. The training seal is the SHA-256 of `reports/sector-menus.json`. The evaluation seal will instead be the published hash of the complete choices. Use a clean worktree for `--record`. An existing record can be checked with `--check` or fully recomputed with `--verify`. The [prefix](../scripts/workshop/sector_prefix.py) requires the pinned GPT-OSS checkpoint. It can be computed before the training measurements finish.

```sh
SEAL=1f54b4e4a22b90416dc58cd20aa29c4bdc74d960e889f7f1c5734d1b96bbdc5c
python scripts/workshop/sectors.py train --workers 2 --seal "$SEAL" --verify
python scripts/workshop/sector_prefix.py --tokens
python scripts/workshop/sector_prefix.py --cache runs/sector-features --record
python scripts/workshop/sector_prefix.py --cache runs/sector-features --verify
```

## Repeat the fitting and assessment

Use the [Spark training environment](training.md#run-one-design-on-the-spark) for the [players](../src/nanollm/workshop/sector_fit.py). Only the 996 training prompts and unrotated pass matrices enter the optimizer. The [control and assessment code](../src/atompile/sector_results.py) needs neither a GPU nor the model weights. The training inputs and recorded choices have separate checksums.

- `python scripts/workshop/sector_players.py fit --cache runs/sector-features` fits all three seeds from the verified training features. The final block can be fitted without the cache by leaving that option out. Add `--verify` for CPU verification of the saved runs including the training losses and matching supervised starting points.
- After publishing the fit, `python scripts/workshop/sector_players.py propose` writes every control, prediction and tester action before measuring any evaluation drawing. Add `--verify` to compare the saved scores with the decision file. It stores the actual vocabulary scores. Subtract frozen digit scores in float32 before selecting a tester digit. Relabelled choices are in the order shown to the model. The grader converts them back to the original drawing order.
- Set `CHOICES` to the published digest of `reports/sector-choices.json` before running `python scripts/workshop/sectors.py test --workers 2 --seal "$CHOICES" --record` and again with `--verify`.
- Once the two calculations match, use `python scripts/workshop/sector_report.py --seal "$CHOICES" --record` to write a new summary or `--verify` to compare against the recorded one. Results are grouped by parent. A random choice uses the expectation over six trials, including in every comparison with a trained policy.

For each diagnostic threshold and orientation only the hindsight rule can change its choice using new answers. It takes the first maximum of the deployment score for that panel. The other designers keep their original choices. The three fitting seeds and six possible random actions count as repeated choices on the same parent. The minimum across sectors for a chosen action gives its worst change. We average that quantity over parents and choices separately from the mean change over all sectors.

## Play one training game

The [PettingZoo environment](../src/nanollm/workshop/sector_env.py) reads only the training games. Each player sees the same pair mass, initial spring score and six candidate rows. The players choose simultaneously. The info returned by `step` includes the chosen carbon paths, the edited body and the change at the chosen load. Repeated `reset` calls with the same ID let you try every move on one shape. No LAMMPS, model or GPU is needed.

Use `uv sync --frozen --extra rl` and an unpacked copy of the [Sectors archive](../src/nanollm/workshop/sector_archive.py). Supply its directory and trusted manifest hash. The following example chooses edit C and a load between 225° and 270°.

```python
from nanollm.workshop.sector_env import SectorDuel, DESIGNER, TESTER

game = SectorDuel(folder, sha256=manifest)
view, info = game.reset(seed=5)
print(info[DESIGNER]["prompt"])
_, rewards, ended, truncated, report = game.step({DESIGNER: 2, TESTER: 5})
print(rewards, report[DESIGNER]["change_ppm"])
print(report[DESIGNER]["remove"], report[DESIGNER]["fill"])
```

The [table reader](../src/atompile/sector_tables.py) also works without the RL extras. It rebuilds parent and child atoms, bonds and hydrogen caps from three stock records and the carbon indices. The larger `games` table contains action labels, so use `sectors.observe` before handing an example to a player. The `measurements` table keeps the checks and all sixteen readings per drawing. The separate `decisions` table distinguishes the position shown to the model from the physical edit. These public examples are for practice.

## What goes in a checkpoint?

The [exporter](../scripts/workshop/export_sectors.py) keeps the unmodified base scores, all three seeds of the supervised, uniform-opponent and self-play designers, and the three self-play testers. There are twelve PEFT adapters, each with 331,776 learned values. The base model is a separate download. The default adapter is always the first self-play seed, regardless of the grade.

- The [shared adapter checks](../src/nanollm/workshop/role_io.py) load each projection with PEFT, compare the outputs against direct multiplication and check the assistant token boundary with two interfaces to the same tokenizer. Rebuild and Sectors share these tools. The weights and the meaning of a response are separate in each study.
- The [CPU recovery](../src/nanollm/workshop/sector_package.py) reconstructs the losses, rules, predictions and grades from the recorded scores and tables. It has access to the labels. Training sees the training labels alone.
- The [GPU replay](../scripts/workshop/replay_sectors.py) starts from fresh activations for every question in both orders. It requires exact equality of all 80,960 restricted logits and all 11,440 decisions. One more check repeats the first request through the [single-question interface](../src/nanollm/workshop/sector_player.py). The model gets no labels or edit indices.

After relabelling the six options, the displayed letter B means physical edit E. The example records both `letter` and `physical`. Always use `physical` to rebuild the edited structure from the original data. The sectors keep their numbers in both orders.

## How hard are the training menus?

The [two passes](../reports/sector-train.json) agreed on 6,972 systems with 16 loads each. The [measurements](../reports/sector-train.json.gz) include all 111,552 individual responses. One child appeared twice. Five systems, all from `opening.0476`, would have exceeded the original work discrepancy limit on the first solve. After the same correction everywhere, the largest discrepancy was below $4 \times 10^{-13}$.

Of 996 menus, **958** had choices with different scores. One or more edits passed all eight sectors on 711 menus. On 36 menus none of the six edits passed even one sector. The remaining 249 had some partial success but no perfect edit.

| Selection rule | Mean training score |
| --- | ---: |
| First letter | 0.37989 |
| Uniform over letters | 0.38836 |
| Lowest estimated loss | 0.11609 |
| Largest estimated gain | 0.71662 |
| Largest estimated gain minus loss | 0.72214 |
| Ridge regression, scored on its own training set | 0.74868 |
| Best edit after seeing the answers | 0.78903 |

The regression only has 0.04035 points of headroom on its own training cases. Performance on the site-by-site drawings can be different. All the choices and scores in this section refer to the ellipse training set.

## What did the players learn on the ellipse drawings?

The [training record](../reports/sector-fit.json) covers all three fitting seeds and all twelve adapters. Each seed includes 11,952 games. CPU recovery from the recorded logits matched the training means to within $5 \times 10^{-8}$. Fitting from the cached features took 248 seconds in total on the Spark.

| Designer | Seed 2731503 | Seed 2731504 | Seed 2731505 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Frozen model | 0.39295 | 0.39295 | 0.39295 | 0.39295 |
| Supervised | 0.54449 | 0.53483 | 0.53175 | 0.53702 |
| Uniform opponent | 0.60693 | 0.60009 | 0.56997 | 0.59233 |
| Self-play | 0.60404 | 0.60097 | 0.56783 | 0.59095 |

A learned tester did little to separate the two reward-trained designers here. In every seed the tester put its most likely choice in sectors 1 and 2 on at least 984 of 996 prompts. We will keep all the seeds, including the weakest one. The next check uses fresh prompts and the shuffled versions of the same questions.

## Do the letters change the design?

**Often.** For [all 440 menus](../reports/sector-choices.json) we moved D, E and F to the front, reassigned A through F and asked the same players to choose again. We undid the change in lettering before comparing the actual edits. These counts were available before measuring a single test stiffness.

| Designer | Same physical edit, seed 2731503 | Seed 2731504 | Seed 2731505 | Same edit overall |
| --- | ---: | ---: | ---: | ---: |
| Frozen model | — | — | — | 0/440 |
| Supervised | 57 | 38 | 51 | 146/1,320 |
| Uniform opponent | 83 | 75 | 59 | 217/1,320 |
| Self-play | 87 | 63 | 56 | 206/1,320 |

A uniform independent choice in each ordering would agree one time in six on average. On the original prompts the self-play designers chose F **782** times and never chose B or D. The estimated net gain rule chose every letter at least 68 times in its 440 decisions. The strong effect of position on the model's decisions limits what any improvement in average score could establish about its understanding of the edits.

The Spark read 149,040 prompt tokens per order. The [decision record](../reports/sector-choices.json) includes both sets of restricted logits, tester decisions and the engineering controls. We locked these choices before computing the sector responses of the evaluation drawings.
