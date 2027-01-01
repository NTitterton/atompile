# Can an opening find a better shape?

On the four [lightest nominated drawings](four-cuts.md), we chose the cuts from one list made on [Move 42](trim-exchange.md). Every cut changes the surface. Two neighboring carbons that were impossible to remove before may now form an exposed chain. Removing that chain can reveal another one. **Can a wheel improve over several generations if its menu of edits evolves with it?**

We start at **121,998.151 Da** including the driver. The amount of material stays fixed. These are changes to candidate drawings. A procedure for manufacturing a working device would need separate evidence.

## What counts as a new shape?

Each round starts from the actual carbon occupancy of the current wheel. Find an exposed chain of two to ten carbons and fill a gap of equal size somewhere else. The [exchange rules](../src/nanollm/workshop/patches.py) preserve carbon count, hydrogen count and number of carbon bonds. The gear builder reconstructs the caps, checks clearance, coordination, connectivity and balance, and verifies that reversing the exchange recovers the parent. Keep the hub, outer teeth and driver fixed. The change in center of mass in the plane of rotation must stay within 0.05 Å of the uncut reference.

On Move 42 the original 20 cuts and 77 possible restorations touch **525 carbon sites**. At least one occupied or empty site beyond those 525 must differ from Move 42 after **every** exchange. We record every such site. This proves the whole drawing cannot come from selecting any combination of the old 97 paths, including the proposals in [Two Bridges](two-bridges.md). A wheel may still reuse many of the old cuts.

## Give both searches the same number of full solves

The [rules](../configs/evolving-paths.json) fix four starting wheels. These are all earlier nominations at this mass. Run two separate searches from each.

| Method | Next child to try |
| --- | --- |
| Field | Use the four current displacement fields and relax the vicinity of the proposed exchange. Try the highest estimated worst signed margin first. |
| Shuffle | Use a deterministic pseudorandom order based on the seed, initial wheel, round, parent and exchange. |

Each generation gets up to **32 new full spring calculations**. In the first generation there is just one parent. Keep the four children with the highest resolved worst margins for the next round. Give one turn to each parent in order and repeat until the budget or menus run out. Keep the best seven model-readable candidates across the entire history of each search. Each search can reach 12 generations, giving a maximum of **3,072 trials** across both methods and all four starts.

Discard no failed solves from the counts. Skip invalid geometries before spending a full solve. Skip repeated carbon drawings within the same search. Different searches can rediscover the same wheel. On equal margins prefer the smaller carbon SHA-256 in ascending text order. A repeat runs the populations and the full solves in each generation in reverse order. The record of every generation must agree.

Both methods rank survivors with the same full spring calculation. The field method spends more on proposing candidates. We report what that buys per complete drawing tested. The comparison does not hold total runtime fixed.

## Why relax the neighboring atoms?

Apply a unit torque to opposite rim sectors and hold the hub fixed. For linear springs let `f` be the force vector, `u` a displacement and `D` the matrix that maps displacements to stiffness-weighted changes in spring length. The equilibrium work is the maximum of

`2 fᵀu − ‖Du‖²`.

The best work available in a smaller set of displacements is therefore a lower bound on the full response. The [local calculation](../src/nanollm/workshop/response_field.py) starts from the current solution. Keep the forces unchanged. Remove the springs that depend on deleted sites and include the ones that now exist. A second-neighbor spring can depend on a third, intervening atom. We check those dependencies too.

Allow the added atoms and surviving carbons within ten bonds of either edited chain on the full stock lattice to move. Keep the hub and loaded rim at their parent displacements for this estimate. The trial calculation takes place in a region with no externally applied forces, so minimizing the new local strain energy maximizes that work expression. Carry out the calculation for all four diameters. Scale the two measured twists on each diameter of Move 42 by the estimated change in compliance. The worst distance to the 20–40 millidegree band ranks the exchanges. A lower bound on work does **not** establish success on a two-sided angle test.

For the final spring score, rebuild the child with all new hydrogen caps. Let the entire free carbon network respond. Check the work bound for every resolved field proposal. The AIREBO force test remains separate.

### Calibrating on familiar exchanges

We used the already published four-cut springs to choose the local calculation. From the four starting wheels, 8, 9, 12 and 7 legal exchanges lead to previously solved drawings. They are outside the new search. We compared predictions with those 36 directed moves and checked all 151 within-start pairs.

| Relaxed region | Mean absolute error in worst margin, millidegrees | Correct pair order | Best exchange selected |
| --- | ---: | ---: | ---: |
| Added sites only | 3.067 | 103 / 151 | 1 / 4 |
| Two bonds, editable sites | 1.837 | 106 / 151 | 1 / 4 |
| Six bonds, editable sites | 1.127 | 105 / 151 | 2 / 4 |
| Six bonds, including mobile sites outside the edit window | 0.957 | 108 / 151 | 1 / 4 |
| Eight bonds, including mobile sites outside the edit window | 0.794 | 115 / 151 | 2 / 4 |
| Ten bonds, including mobile sites outside the edit window | **0.656** | **123 / 151** | **3 / 4** |

The larger neighborhood still overestimated the available margin on all 36 moves. The changes are useful for deciding which shape to test. The measurements on new children will tell us how well this choice travels. The initial report includes all ten versions examined, including the less accurate ones.

## What does the model do?

The spring search makes the candidate pool. Each of four starting wheels contributes seven candidates per search, up to 56 distinct candidates overall. The [Eight Signs](eight-signs.md) forecasters see only mass, torque and the eight signed spring estimates, in the same four presentation orders as before. A drawing needs a resolved estimate in the original prompt range for all eight signs. Compare only candidates in the same starting wheel's pool. Duplicate geometries keep their memberships.

Each of the base model, supervised ensemble, fixed-opponent ensemble and self-play ensemble nominates one candidate per start. Maximize the **smallest pass probability**. Break ties by the sum of the eight probabilities, then the worst spring margin, then the smallest carbon hash. Use the published precision of eleven decimal places. Each search also nominates its best spring finalist. The best spring margin across both pools selects one of these two.

Freeze all seven tickets per start before opening the new force outcomes. Each distinct drawing gets the same eight independent loads at **1,070 pN nm**, each followed by release, as in Four Cuts. Repeat the measurements in reverse order. A complete pass needs a valid result in the angle band and a successful return on every sign. Retain incomplete, damaged and unresolved attempts as failures.

The primary question is whether **any of the four self-play choices passes all eight tests**. Compare the sum of signed successes on those four tickets with the best-margin policy on the same pools. Also report the other nominators, all cases of agreement, improvements over the original wheels and all complete successes. Four related starting wheels give little information about unrelated machines.

## Reproduce the search

Use the [workshop environment](../AGENTS.md#checks) with one BLAS thread. Keep the working directory on the same machine for the two traversals. `STARTS` and `SEARCH` are the SHA-256 digests of `reports/evolving-roots.json` and `reports/evolving-search.json`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=scripts/workshop/evolving_paths.py
python "$run" confirm --starts "$STARTS"
for phase in measure repeat verify
do
    python "$run" "$phase" --starts "$STARTS" --root "$WORK"
done
python "$run" check --starts "$STARTS" --search "$SEARCH"
```

The [runner](../scripts/workshop/evolving_paths.py) can resume from the last whole generation. Use `roots` to write a new initial report, omitting `--starts`. Use `record` before `verify` to write new search files. `check` only needs the published files. It follows the parent of each child, replays the exchange, reconstructs the carbon set and recomputes the population rankings from the recorded stiffness values. `measure` and `repeat` rebuild the geometry and redo the sparse solves.

## Which exchanges can the first round use?

These are counts and **local estimates** before solving any new child. Read the [initial exchange lists and calibration data](../reports/evolving-roots.json). Reproduce them on the Spark with `confirm`.

| Initial cuts | Available pairs | Reach a new site | Pass all geometry checks | In both batches of 32 | Best local margin, millidegrees |
| --- | ---: | ---: | ---: | ---: | ---: |
| 04, 07, 14, 15 | 411 | 130 | 65 | 14 | −0.669 |
| 04, 10, 13, 15 | 365 | 76 | 67 | 14 | −0.767 |
| 04, 10, 15, 16 | 385 | 105 | 78 | 11 | −1.031 |
| 09, 10, 15, 19 | 407 | 80 | 70 | 17 | −1.627 |

Balance ruled out 111 of the 391 exchanges that reached a new site. Of the 128 field proposals, 56 also appear in the shuffled batches on the same starting wheel. One drawing recurs across starts. The 256 first-round tickets describe **199 distinct carbon sets**. Two enumerations and recalculations of these initial menus gave identical files.

## Did the evolving cuts reach the target?

**One drawing did in the spring calculation.** The guided search found it from three different starting wheels. The shuffled search found none. Both passes of the [search](../reports/evolving-search.json) agree on all 3,072 evaluations. There were 2,447 distinct carbon drawings, 1,536 successful solves per method and no failed solves.

Each entry is the worst signed margin in millidegrees. Positive means all eight predicted twists lie strictly inside 20–40 millidegrees. All four starting wheels have the same mass. Run 384 new trials per method and start.

| Starting cuts | Initial | Best guided | Best shuffled | Guided advantage |
| --- | ---: | ---: | ---: | ---: |
| 04, 07, 14, 15 | −3.322 | **+0.013** | −0.448 | 0.462 |
| 04, 10, 13, 15 | −1.238 | **+0.013** | −0.746 | 0.760 |
| 04, 10, 15, 16 | −1.856 | **+0.013** | −0.871 | 0.884 |
| 09, 10, 15, 19 | −1.551 | −0.720 | −1.513 | 0.794 |

The first three paths reached carbon hash `754685e6b489` in generations 7, 6 and 6. These are three routes to one result. The occupancy changed at 66, 60 and 60 sites respectively relative to the starting wheels. The final drawing differs from Move 42 at **13 sites outside** every original path. The shift of the center is 0.0274 Å.

The largest estimated twist is **39.9866 millidegrees** on 2–6 +. Even a small estimation error could push that past the upper limit. No earlier simulation of a shared ancestor can certify this drawing. The 56 finalist positions contain 43 different wheels for the forecast step. The eight signed force tests and recovery checks come after nominations.

The [compressed action history](../reports/evolving-search.json.gz) includes every parent reference and exchange. A separate reconstruction applied the changes to each starting carbon list, hashed the resulting sorted lists as little-endian 64-bit integers, recomputed all margins from the stiffnesses and recovered all eight sets of seven finalists.

## How many drawings can the model distinguish?

The [registered inputs](../reports/evolving-questions.json) describe 43 carbon sets but only **40 distinct prompts** before rotation. Three drawings have the same rounded angle estimates. Another two share a second set. The model receives just the mass, torque and eight estimates in integer microdegrees. Give identical inputs the same predictions, then let every distinct drawing compete. Near the top, even one microdegree can influence a tie.

Twenty-four historical control wheels fill the remaining positions. Four views per input give 256 contexts and 65,280 tokens before padding. Here 40 is a multiple of four, so the controls already occupy their original groups of four in the last layer. This gives a check on the [First Miss batch discrepancy](first-miss.md#why-preserve-the-groups) before using the force results.

## Which shapes did each player nominate?

The [filed choices](../reports/evolving-choices.json) contain **10 distinct wheels** across 28 nominations. Numbers refer to `grown-NNN` in the record. Three starting drawings share the same guided winner and the same self-play alternative.

| Initial cuts | Guided | Shuffled | Margin | Base | Supervised | Fixed opponents | Self-play |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 04, 07, 14, 15 | 019 | 008 | 019 | 020 | 003 | 019 | 003 |
| 04, 10, 13, 15 | 019 | 030 | 019 | 038 | 003 | 019 | 003 |
| 04, 10, 15, 16 | 019 | 032 | 019 | 032 | 003 | 019 | 003 |
| 09, 10, 15, 19 | 033 | 021 | 033 | 021 | 033 | 033 | 040 |

The spring rule and fixed-opponent ensemble select **019** from the first three pools. It is the only drawing inside the target range in the spring calculation. The self-play ensemble gives its weakest direction a pass probability of 45.42%. It prefers **003** at 46.76%, even though the spring estimate there exceeds the upper limit by about 0.1005 millidegrees. Both probabilities refer to one direction at a time.

For the last starting drawing, all eight rounded inputs for **040** exceed the corresponding inputs for **033** by just one microdegree. The self-play ensemble still assigns their weakest directions 30.06% and 27.24% respectively. That sensitivity is a reason to check both candidates with the force model. A change in forecast alone does not establish a mechanical difference.

Both GPT-OSS traversals matched for all 48,640 new scores. Here all 29,184 repeated control scores also matched the original group, in addition to the full 116,736-score replay. The [batch check](../reports/sign-controls-evolved.json) confirms that the discrepancy seen with 41 new inputs in First Miss disappears for these 40 inputs when the groups of four stay intact. Other inputs and groupings could still behave differently.

## Reproduce the nominations

Use the [Eight Signs](eight-signs.md) tokenizer and eighteen trained adapters. The [runner](../scripts/workshop/evolved_players.py) first registers the distinct inputs and their membership in every finalist pool. For the two GPU traversals, fill unused positions in a batch of 64 with historical queries from the original evaluation. Each supplies 1,216 binary32 scores. The [First Miss control experiment](first-miss.md#why-preserve-the-groups) found differences when old queries acquired new neighbors in the final batch. We registered the following procedure before the Evolving Paths model runs. Keep all finalist scores from the registered 64. Also run the first 96 historical wheels in their original order. Check the repeated inputs and activations byte for byte and require exact agreement on all 116,736 historical scores. Archive both sets of scores. Use only the controls from the second pass when checking against the old archive. The controls never enter the nominations.

```sh
model=scripts/workshop/evolved_players.py
python "$model" confirm --search "$SEARCH" --plan "$QUESTIONS" --checkpoints "$CK"
replay=scripts/workshop/sign_controls.py
for phase in predict repeat
do
    python "$replay" evolved "$phase" --plan "$QUESTIONS" --models "$ADAPTERS" \
        --checkpoints "$CK" --output "$PREDICTIONS"
done
python "$replay" evolved verify --plan "$QUESTIONS" --output "$PREDICTIONS"
python "$replay" evolved check --plan "$QUESTIONS" --picks "$CHOICES" --proof "$PROOF"
python "$model" check --plan "$QUESTIONS" --picks "$CHOICES"
```

Use the digests of `evolving-questions.json` and `evolving-choices.json` for `QUESTIONS` and `CHOICES`. Set `PROOF` to the SHA-256 of `sign-controls-evolved.json` in `reports/`. For fresh artifacts, run `questions` before `confirm` without `--plan`. Run `evolved record` before `evolved verify` with the same options. Use a separate output folder from the model files. The [CPU check](../src/atompile/evolved_players.py) needs neither the checkpoint nor GPU state. It recovers the four presentations and all proposals from the recorded logits. Model ties use exact integer comparisons of the rounded probabilities.

## Repeat the service test

Set `LIBRARY` to the same [LAMMPS build](bevel-flex.md#reproduce-the-comparison) as Four Cuts. Give `LOADS` a separate local directory for working measurements. Set the thread limits as for the search.

```sh
forces=scripts/workshop/evolved_loads.py
for phase in inputs measure repeat verify
do
    python "$forces" "$phase" --questions "$QUESTIONS" --choices "$CHOICES" \
        --root "$LOADS" --library "$LIBRARY" --workers 2
done
python "$forces" check --questions "$QUESTIONS" --choices "$CHOICES"
```

Use `record` before `verify` for a new report. The [force runner](../scripts/workshop/evolved_loads.py) rebuilds the finalists, checks the unchanged exterior and spring stiffness, and verifies the force distribution. The [grader](../src/atompile/evolved_loads.py) assigns every measurement back to its starting wheel and policy. The primary count covers all four self-play tickets even if two point to the same final wheel. Counts of distinct geometries exclude repeats.

A test counts even if it stops before producing a valid loaded state. On the earlier four starting wheels the grader reproduced 32 signed decisions from 66 saved states. The positive 2–6 load on `04, 07, 14, 15` stopped. It supplied neither a loaded state nor a release. The denominator includes this failure.

[Follow the wheel in the gallery](../site/README.md#a-wheel-evolves) to inspect every visited drawing and the proposals selected for the load tests. Step back along the actual parents of a visit or choose a different one.

## Retrace an exchange

[Carbon Lineages on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/carbon-lineages) includes every visit, the original parent links, finalist prompts, readouts and signed test records. The checked manifest SHA-256 is [`1d3d0c9d75d18b29f4e79863472f30654eaf8d60286117b6010232fb34a64526`](https://huggingface.co/datasets/nicktitterton/atompile/blob/70f1559d99f236bd520c7cd345c72f691fb6593e/manifest.json). The full dataset contains outcomes. Download just the four geometry tables to rebuild a visit.

A **visit** is a proposed wheel that reached the simultaneous spring calculation. A **drawing** is a unique set of occupied carbon sites. Two searches can arrive at the same drawing. Keep both visits so that you can retrace the routes. Count that wheel once when counting distinct designs or physical trials.

The [reader](../src/atompile/carbon_lineages.py) uses AtomPile with NumPy and PyArrow. Download just the geometry tables from a source checkout with the project environment active.

```sh
export PYTHONPATH=src
python scripts/download_tables.py carbon-lineages --limit-mb 16 \
  --table rotors geometry --table cuts geometry \
  --table paths geometry --table edits geometry
```

```python
from atompile import carbon_lineages as carbon

db = carbon.evidence("artifacts/tables/carbon-lineages")
lab = carbon.library(db)
root, arm = carbon.BRANCHES[0]
last = next(reversed(lab.histories[root, arm]))
for move in lab.trace(root, arm, last):
    print(move["generation"], move["remove"], move["fill"])
driver, wheel = lab.build(root, arm, last)
print(wheel.signature(), (driver.mass_mDa + wheel.mass_mDa) / 1000)
print(wheel.numbers[:5], wheel.xyz[:5], wheel.bonds[:5])
```

The example uses the last recorded visit on the first branch. It makes no claim about that wheel’s quality. The driver and follower have separate local coordinate frames in angstroms. The zero-based carbon indices refer to the uncut mask 963 follower, before renumbering or adding hydrogen caps. Each move gives two lists. Remove the first list from the occupied set and restore the second. The `novel` field describes **all** differences outside the original 97 paths relative to Move 42. It can include changes inherited from earlier generations.

The Spark rebuilt the first 256 registered proposals from their edit lists alone. Every atom number, coordinate, bond, cap count and center shift matched the original builder. The visits comprised 199 distinct follower structures. All 256 had 6,589 carbons, 3,506 hydrogens and 11,425 carbon–carbon bonds each. Their combined mass with the driver was 121,998.151 Da.

### Compare the recorded outcomes

Join `edits` and `springs` on start (`root`), search method (`arm`), generation and turn. Check the carbon hash too. A null solution is a failed solve. An absent field estimate is expected for the shuffled method. The `menus` table records skipped proposals by reason and commits to the original ranking by digest. It does not contain the geometry of every skipped proposal.

The four geometry tables reveal where the search went. Use them for reconstruction and analysis. For a blind forecast use just the desired `questions` split. Keep all views, repeated carbon hashes and related trajectories together. All four starts derive from one parent wheel, so this is a single design family.

```sh
python scripts/download_experiments.py carbon-lineages
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c 'from atompile import carbon_lineages as m; print(m.replay(m.evidence("artifacts/experiments/carbon-lineages")))'
```

The [audit](../src/atompile/lineage_replay.py) walks the recorded actions, checks the first-round commitments, recomputes the beam and the finalist selections, verifies old controls and grades the signed records. It uses the reported work bounds, stiffnesses and force traces as observations. The [builder](../src/nanollm/workshop/lineage_archive.py) checks them against the original receipts. To repeat the actual simulations use the study procedure above.

## Did the evolving wheels pass the force test?

**No. All ten wheels failed both signs on diameter 2–6.** The other three diameters gave 17, 17 and 12 passes out of 20 each. At 121,998.151 Da, even the only spring winner bent too far. Wheel `grown-019` had an estimated twist of 39.98662 millidegrees on 26+. The atomic force test gave 40.81480, outside the 20–40 range. Its opposite sign gave 40.79788. It returned successfully after all eight loads.

The [results](../reports/evolving-paths.json) count one nomination per starting wheel. Each start gives a nominee eight signed tests. The last column compares the four nominees with the four original wheels, which passed 22 of 32 tests.

| How the wheel was selected | Start 1 | Start 2 | Start 3 | Start 4 | Total | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guided search, spring margin or fixed opponent | 6 | 6 | 6 | 6 | **24** | +2 |
| Self-play or supervised | 5 | 5 | 5 | 6 | **21** | −1 |
| Shuffled search | 3 | 5 | 6 | 4 | 18 | −4 |
| Frozen GPT-OSS | 5 | 0 | 6 | 4 | 15 | −7 |

Self-play missed its primary goal. It selected `grown-003` three times, and all three lost the same 37+ test relative to `grown-019`. These three losses represent **one distinct comparison**. On the last start, `grown-040` and `grown-033` passed the same six tests. Supervision alone produced the same choices as self-play on the first three starts and picked `grown-033` on the last.

A different drawing came closest. The shuffled search and the base model both nominated `grown-032` from start 3. Its largest twist was **40.45207 millidegrees**. That is the smallest miss among the wheels with six passes and eight returns. [Light Drive](light-drive.md) takes the winner of that ranking into the motion test, even when the static target remains out of reach.

Across 80 distinct signed tests, 46 passed, 20 returned after twisting too far, six valid loads failed the return requirement and eight lacked a valid loaded angle. All eight invalid outcomes were on `grown-038`. The spring filter predicted 55 passes, including 11 misses. It rejected two that passed. Both traversals on the Spark agreed on all [168 stored states](../reports/evolving-paths.json.gz). A separate check recovered the 80 grades and the outcomes of all 28 nominations.
