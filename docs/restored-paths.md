# Can we make a lighter gear by putting carbon back?

[Move 42](trim-exchange.md) weighs 122,294.479 Da with its driver. Its worst measured twist at 1,070 pN nm was 39.704 millidegrees, close to the limit of 40. [Four Cuts](four-cuts.md) brought the mass under 122,000 Da, but none of its four nominations at that mass stayed within the twist limits in every direction.

Try a different interior at **exactly 121,998.151 Da**. Take out five chains and use some of the saved material to fill a different opening. A short path across an opening might help more than the material we lost. The original tooth surfaces, hub and driver must stay the same.

## Which drawings count?

Use only the parent’s 20 removable chains and 77 paths that can fill openings. Every path has two to ten carbons. A pair of paths may neither overlap nor share a bond. Choose all six on Move 42 before changing anything. Delete exactly 24 more carbon atoms than we restore.

Removing a chain of length `n` removes `2n − 1` carbon bonds. Each removal costs two hydrogens after capping, and each restoration returns two. The six edits together leave **24 fewer carbons, 8 fewer hydrogens and 44 fewer carbon bonds** than Move 42. This is the same formula as removing 24 carbons in four pieces.

| Restored carbons | 2 | 4 | 5 | 6 | 7 | 8 | 10 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Distinct carbon placements | 3,348 | 155 | 385 | 2,827 | 957 | 25,492 | 1,155 | 34,319 |

The [geometry builder](../src/nanollm/workshop/restored_paths.py) rebuilds each body with all its hydrogen caps. It checks clearance, protected sites, carbon coordination, connectivity, and the shift of the center of mass in the plane of rotation. A shift above 0.05 Å fails. We retain the reason for excluding a placement. For each eligible body solve four spring problems and use the eight measured twists on Move 42 to calibrate the estimates.

## What does a designer get to see?

Use the [released GPT-OSS-120B players](bounded-chains.md). Each marker describes one addition or removal. For additions, estimate the gain by letting the new chain settle while holding the old carbon sites fixed. For removals, count the strain energy lost with that chain. We checked all 43 restoration estimates that have a counterpart in the original exchange calculation. The 20 removals retain their Four Cuts markers.

The prior uses the visible estimate bin with a positive sign for restoration. The trained policies can add a bounded correction. Sum all six scores and maximize, breaking ties by the five ordered cut numbers followed by the restoration number. Score supervision, a fixed distribution of challenges, self-play and all nine individual seeds. Also test the original GPT-OSS model, the signed unrounded estimates and the prior alone. The full spring search can see how all six edits work together. It maximizes the worst estimated twist margin across eight loads. Missing spring solutions come last.

## What would count as a win?

The [primary test](../configs/restored-paths.json) gives the self-play ensemble **one proposal**. That drawing must pass all eight independent signed loads and releases at 1,070 pN nm. Use the [same single-step AIREBO tests](trim-service.md#two-different-tests) as Four Cuts. A pass requires a resolved equilibrium, no damage, 20–40 millidegrees of twist in the load direction, and recovery on unloading. Keep unresolved trials in the denominator. A success shared with the prior would leave the contribution of learning unclear.

Freeze all nominations before new force tests. Compare the first four proposals from self-play, the prior and the full spring search. Separately give self-play, the prior and unrounded estimates 32 proposals each and let the spring model choose one from each set. Reuse a measurement when several methods submit the same drawing. Report each budget separately.

These are changes inside one wheel. We test local deflection and return. Launching a machine, surviving a long run and building it would need separate evidence.

## Reproduce the scan

Use the [checkout environment](../AGENTS.md#checks) with the original machine inputs and a fresh work directory. The [scan](../scripts/workshop/restored_paths.py) checks the 97 distinct markers and verifies the complete action order. It builds a second copy of the inventory in reverse, including independent spring solutions. Each block has a digest so an interrupted scan can resume.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
scan=scripts/workshop/restored_paths.py
python "$scan" inputs
for phase in measure repeat verify
do
    python "$scan" "$phase" --root runs/restored-paths
done
```

To make the initial reports in a checkout without them, run `record` after `repeat` and before `verify`. The [reader](../src/atompile/restored_paths.py) validates the candidate order and checks every margin from the four stored stiffnesses. The two traversals on one Spark check repeatability. They share a solver and the same model of elasticity.

## Score the restored paths

Use the [Bounded Players release](bounded-chains.md) and the GPT-OSS-120B checkpoint from the original study. Set `CHECKPOINTS` to the folder containing the base checkpoint. The [runner](../scripts/workshop/restore_players.py) uses one 136-token context per path. The [model code](../src/nanollm/workshop/restore_players.py) visits the paths in both orders, reverses the nine adapters on the second pass and requires matching hidden states and logits. It checks the unmodified model as well.

```sh
python scripts/download_experiments.py bounded-players
players=scripts/workshop/restore_players.py
for step in inputs first repeat
do
    python "$players" "$step" --root runs/restore-players --checkpoints "$CHECKPOINTS"
done
```

The 20 removal markers must reproduce every original logit pair. The 77 restoration markers occupy a separate range. Restoration number 4 and removal number 4 refer to different paths and have separate scores. The [CPU scorer](../src/atompile/restore_players.py) restores the original numbering, adds six endpoint scores per design, and rounds the total times 100,000,000 with ties to even. The learned corrections have the same sign convention, scaling and rounding as [Four Cuts](four-cuts.md#ask-the-same-model-a-new-question). We retain the top 32 and a digest of the entire ordering for each method.

## Check the physical test

The [force runner](../scripts/workshop/restore_loads.py) first rebuilt the 11 earlier wheels and checked the 185 available states against their original measurements. It then relaxed drawing `four-09-10-15-19` again and repeated its eight signed tests and eight releases. All 17 states matched on the Spark. This checks the implementation on known geometry. Each new placement still has to earn its own result.

For the new drawings, require the recorded carbon sites, hydrogen count and center shift. Check the driver, tooth surface, mass and dimensions before starting. Build the bodies again for the second pass. The [scorer](../src/atompile/restore_loads.py) keeps shared nominations together and counts one result at each distinct drawing, with the full voting record.

```sh
loads=scripts/workshop/restore_loads.py
python "$loads" reference
python "$loads" control --root runs/restore-loads
# Set CHOICES to the SHA-256 of the recorded nominations
for phase in inputs measure repeat verify
do
    python "$loads" "$phase" --root runs/restore-loads --choices "$CHOICES" --workers 2
done
```

Use `record` before `verify` to create the reports in a fresh checkout. Use `check` to grade a published archive without LAMMPS. [Paired Supports](paired-supports.md) uses the same placements for a separate question about choosing a repair given the damage to a wheel.

[Two Bridges](two-bridges.md) expands the search to six removals and two restorations. At the same mass, 1,772,033 plans satisfy the carbon path constraints before the balance and clearance checks.

## What did the spring search find?

After [publishing the menu choices](https://github.com/NTitterton/atompile/commit/8acba6b2bacdcbcbe20b11fe82028a36c1078b6f), we opened the [full scan](../reports/restored-paths-list.json). Its two file hashes match the ones recorded before making the menus. Both traversals on the Spark gave the same results. The balance check rejected 23,460 of 34,319 edit programs. Every one of the remaining 10,859 distinct drawings had a spring solution.

**No eligible drawing kept all eight estimated twists inside 20–40 millidegrees.** The median worst margin was −3.38343 millidegrees. Even the best estimate missed by about 1.00224 millidegrees. A spring forecast outside the range can still pass an independent [AIREBO test](#check-the-physical-test). We keep the original nominations and test budgets.

| Restored carbons | Balanced drawings | Best estimated margin, millidegrees |
| ---: | ---: | ---: |
| 2 | 954 | −1.91001 |
| 4 | 22 | −2.10625 |
| 5 | 104 | −1.64342 |
| 6 | 1,048 | −1.00224 |
| 7 | 200 | −1.55499 |
| 8 | 8,196 | −1.16752 |
| 10 | 335 | −1.75654 |

The [compressed records](../reports/restored-paths-list.json.gz) keep every failed balance check. All rows use the same driver and the same pair mass. Restoring a longer path requires a correspondingly larger cut.

## Which drawings go to the force field?

The [16 selectors](../reports/restored-paths-choices.json) named eight distinct first choices. Including the four-choice and refinement budgets gives **12 distinct drawings**. The same 1,940 GPU logits repeated on the reverse traversal. A second implementation recovered all 16 complete rankings from the published scores.

| One choice | Five cuts | Restore | Estimated worst margin, millidegrees |
| --- | --- | ---: | ---: |
| Self-play | 8, 9, 10, 15, 19 | 8 | −2.46522 |
| Fixed opponent | 8, 9, 10, 15, 19 | 8 | −2.46522 |
| Supervision | 9, 10, 15, 17, 19 | 44 | −2.40833 |
| Original model | 7, 11, 13, 15, 19 | 38 | −2.95902 |
| Local rule | 9, 10, 15, 18, 19 | 13 | −1.14511 |
| Unrounded local rule | 4, 10, 15, 16, 18 | 13 | −1.65952 |
| Full spring search | 0, 4, 10, 15, 18 | 13 | −1.00224 |

The restoration column uses a separate numbering scheme from the cuts. The spring model prefers the second self-play nomination to the first. That second proposal is the local rule’s first choice. Within a budget of 32, the local and unrounded rules both recovered the full spring search winner, at ranks 25 and 12 respectively. The independent tests will include the cut sets that the spring comparison disfavored.

## Where did every restored gear bend too far?

**At opposed sectors 2 and 6, in both directions.** The smallest twists on `26+` and `26−` were 40.45347 and 40.43865 millidegrees. The limit is 40. These failures alone ruled out every one of the 12 [nominated gears](../reports/restored-paths.json) at **121,998.151 Da**. The self-play choice passed six checks out of eight and failed the primary test.

| Opposed sectors | Positive passes of 12 | Negative passes of 12 |
| --- | ---: | ---: |
| 0 and 4 | 12 | 12 |
| 1 and 5 | 12 | 12 |
| 2 and 6 | 0 | 0 |
| 3 and 7 | 8 | 11 |

All 96 load cases resolved. Of these, 67 passed and 28 bent too far but returned. One more bent to 56.70254 millidegrees under `37+` and did not return. A second equilibrium was found on unloading, with a maximum positional change of 0.17317 Å and an energy change of −0.01786 eV. Both traversals on the Spark agreed on all 204 [states](../reports/restored-paths.json.gz), including unloaded and released configurations.

| First choice | Passing directions | Largest twist in millidegrees |
| --- | ---: | ---: |
| Self-play and fixed opponent | 6 | 40.67348 |
| Supervised | 6 | **40.45347** |
| Unmodified model | 5 | 41.21819 |
| Local rule | 6 | 40.62136 |
| Unrounded local rule | 6 | 41.01777 |
| Best spring estimate | 4 | 41.26195 |

The supervised proposal cut paths 9, 10, 15, 17 and 19 and restored path 44. Eight wheels tied on six passes. The supervised proposal had the smallest maximum twist. All three four-choice searches also topped out at six. Rescoring the first 32 nominations by the spring model kept self-play at six but reduced both local rules from six to four. The spring estimate by itself did not rank the measured wheels well.

Only 12 of the 10,859 balanced drawings received the force test. [Light Drive](light-drive.md) takes the strongest available candidate from this panel to a separate drive test. No drawing from this panel is eligible for a joint pass.
