# How much lighter can the compliant gear get?

The [first site searches](body-topology.md) stopped expanding a body as soon as the pair lost 10% of its mass. That rule leaves useful questions unanswered. How much mass could we save by **continuing**? At these lower masses, is it still useful to update the map of which sites carry the twist?

This is an exploratory extension of the public [compliant gear exercise](compliance.md). We specified the search before inspecting the six new static test results or the full load and release cycles. We had seen the original three torsion curves, the two spring-guided openings and all prior spring scores. We also replayed two short prefixes to check proposal and rejection behavior. These practice tasks all use the same H16 rotor family.

## Start both methods at the same drawing

Use the three updated designs from the previous experiment, one for each seed. Each pair already meets the original mass budget. Keep every previous deletion. Leave the hub, rim and teeth unchanged. Compare two methods on **each** starting design.

1. **Once** uses the carbon spring energy map of that starting design throughout.
2. **Refresh** recomputes the energy map on the actual parent of the new cut.

Both methods compute a new spring solution after each successful edit. Only the ranking used to propose a cut changes. Both use the [same spatial averaging, balance correction, hydrogen caps and rejection checks](body-topology.md#from-a-network-to-a-new-drawing).

## Spend the same search budget

Each method gets 512 attempts on each seed. Count duplicates, failed edits, unbalanced designs and solver failures. Use the same sequence of random draws within each pair of methods, starting at the original seed plus 8,000. Search outcomes can change the future pool of parents.

The mechanical goal is 20 to 40 millidegrees of rotation in each direction at 1,000 pN nm with recovery after unloading. The original gear’s fixed-angle stiffness suggests a movement near 19 millidegrees at that load. A shape with 50% to 85% of that stiffness would give roughly 22 to 38 millidegrees under a linear approximation. Since spring predictions can be wrong, keep three overlapping ranges with **lower limits of 50%, 60% and 70%**, all with an upper limit of 85%. Fractions are relative to the unthinned, tooth-edited reference. Spring predictions serve only to choose candidates.

- For each range, keep up to six parents. Rank by lowest mass, then highest spring score, then earliest proposal. The starting drawing is available in every range that it meets.
- Choose one range uniformly. With 10% probability start again from the common starting gear. Otherwise choose uniformly among the parents in the range, falling back to the start for an empty range. Draw a smoothing width, axial scale and target of 42 to 184 more carbon sites.
- Only accept a body if the finished pair gets lighter. Count the driver and all caps. Preserve the [complete rules](../configs/lighter-gears.json) and the [algorithm](../src/nanollm/workshop/lighter.py) with the proposal history.

## Which shape wins?

For each method and each seed, nominate the lightest drawing in each range using the same tie rules. Include the starting drawing if it wins. Leave any empty range empty. A drawing can earn several nominations but only gets one set of measurements. Publish all nominations before testing new designs.

Apply all nine points of the [load and release test](compliance.md#the-design-brief) to every distinct nomination. Within each seed and method, report the lightest passing pair among the three nominations. If none qualifies, report that fact. A release failure, stiffness outside the permitted range or unresolved numerical result cannot be counted as a pass. Show the shared starting gear separately.

Report the outcome for all three seeds. Do not assume the lightest design found is a global minimum. This test asks whether the **isolated follower** deflects by the intended amount and recovers under a static load. It cannot establish the torque available from a moving transmission, service life or generalization to new machines.

## Which designs get the load test?

The [rules fixed before this search](https://github.com/NTitterton/atompile/commit/578fc3432de9670c286da77b3d8b2300b447bd90) yielded **12 distinct drawings in 18 slots**. Each method gets six new mechanical tests. The [nominations](../reports/lighter-gears.json) below are fixed before the load tests of these twelve designs.

| Seed | Map | Minimum prediction, % | Proposal | New cuts | Total C removed | Pair mass, Da | Mass saved | Spring prediction |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 240317 | Once | 50, 60 | 310 | 7 | 1,373 | 119,777.537 | 12.14% | 63.61% |
| 240317 | Once | 70 | 74 | 4 | 1,326 | 120,350.118 | 11.72% | 70.13% |
| 240317 | Refresh | 50 | 434 | 11 | 1,878 | 113,514.414 | 16.74% | 54.10% |
| 240317 | Refresh | 60 | 296 | 8 | 1,744 | 115,154.128 | 15.54% | 60.26% |
| 240317 | Refresh | 70 | 506 | 10 | 1,456 | 118,758.448 | 12.89% | 70.06% |
| 240318 | Once | 50 | 411 | 14 | 1,839 | 113,986.875 | 16.39% | 50.76% |
| 240318 | Once | 60 | 471 | 9 | 1,519 | 117,921.115 | 13.51% | 63.94% |
| 240318 | Once | 70 | 456 | 2 | 1,270 | 121,004.590 | 11.24% | 70.05% |
| 240318 | Refresh | 50, 60 | 129 | 5 | 1,452 | 118,752.060 | 12.90% | 68.31% |
| 240318 | Refresh | 70 | 490 | 4 | 1,334 | 120,223.790 | 11.82% | 71.51% |
| 240319 | Once | 50, 60, 70 | 279 | 3 | 1,167 | 122,273.979 | 10.31% | 77.77% |
| 240319 | Refresh | 50, 60, 70 | 160 | 2 | 1,161 | 122,348.061 | 10.26% | 78.22% |

Count new cuts from each of the three starting drawings. Count removed carbon and mass saved from the original 136,335.168 Da reference. The last column estimates the fraction of original **stiffness**. The [earlier twist test](body-topology.md#did-updating-the-map-help) showed that all six predictions there were optimistic. Only the load measurements can tell us which gears move far enough and which move too far.

The fixed map produced 232 scored proposals, 666 rejections for imbalance, 476 duplicates and 162 edits that left the parent unchanged. Updating produced 153 scored proposals, 831 rejections for imbalance, 462 duplicates and 90 unchanged drawings. The third starting gear resisted further thinning. Across both sets of 512 attempts on it, just 17 proposals earned a score. Every attempt is in the [recorded history](../reports/lighter-paths.json.gz).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/lighter_gears.py --check reports/lighter-gears.json --history reports/lighter-paths.json.gz
python scripts/workshop/lighter_gears.py --verify reports/lighter-gears.json --history reports/lighter-paths.json.gz
```

The first command follows the saved edits, rebuilds the site sets, checks masses and recalculates the spring score of each nominee. The second repeats the entire search including the rankings that guided those edits.

### Measure the nominees

Use the [same LAMMPS setup and loading path](compliance.md#reproduce-the-exercise). The [runner](../scripts/workshop/lighter_response.py) verifies that all twelve have identical shaft and rim atoms and that the finished mass with caps matches each nomination. It calls the original cycle function. The solver checks its readings with a fresh engine after each point. Keep failed or unresolved results. Ignore any second or third nomination of the same drawing when measuring and ranking.

```sh
python scripts/workshop/lighter_response.py --record lighter.json --states runs/lighter
python scripts/workshop/lighter_response.py --verify lighter.json --states runs/lighter
python scripts/workshop/lighter_response.py --check lighter.json
```

The state directory has one subdirectory for each new drawing. For example, `240317-refresh-434/updated-240317.0.bin` holds the unloaded coordinates and forces for proposal 434. The folder identifies the new drawing and the filename identifies its parent from the earlier study and the load index. State files are optional. Their digests always appear in the measurements.
