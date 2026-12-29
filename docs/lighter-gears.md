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

## How light was the best passing pair?

**115,154.128 Da, down 15.54% from the reference pair.** Proposal 296, found with the refreshed map on seed 240317, has 9,298 atoms in the follower. It deflected 37.537 to 37.550 millidegrees over four applications of ±1,000 pN nm. Its largest angular return error was 0.00081 millidegrees. The maximum shift of any atom on release was 0.000022 Å or less. This pair weighs 5.86% less than the [lightest previous pass](compliance.md#which-designs-passed-both-cycles).

The [measurements](../reports/lighter-response.json) repeated in a separate process on the Spark. Seven passed. The only two lighter drawings both moved too far at all four loads. Three other designs hit the solver's +0.5° travel limit during the initial relaxation. Their constrained responses cannot tell us how much the rim would move. The [wider travel check](compliance.md#would-more-solver-travel-resolve-the-remaining-case) keeps its own results.

| Nominee | Pair, Da | Saved | Deflection range, mdeg | Largest return, mdeg | Largest site shift on return, Å | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 240317-once-310 | 119,777.537 | 12.14% | 34.741 to 34.808 | 0.0009 | 0.000009 | passed |
| 240317-once-074 | 120,350.118 | 11.72% | 31.229 to 31.234 | 0.0005 | 0.000010 | passed |
| 240317-refresh-434 | 113,514.414 | 16.74% | 41.650 to 41.687 | 0.0002 | 0.000009 | failed |
| 240317-refresh-296 | 115,154.128 | 15.54% | 37.537 to 37.550 | 0.0008 | 0.000021 | passed |
| 240317-refresh-506 | 118,758.448 | 12.89% | 30.364 to 30.368 | 0.0004 | 0.000014 | passed |
| 240318-once-411 | 113,986.875 | 16.39% | 45.291 to 45.410 | 0.0004 | 0.000011 | failed |
| 240318-once-471 | 117,921.115 | 13.51% | 35.485 to 35.496 | 0.0005 | 0.000017 | passed |
| 240318-once-456 | 121,004.590 | 11.24% | — | — | — | unresolved |
| 240318-refresh-129 | 118,752.060 | 12.90% | — | — | — | unresolved |
| 240318-refresh-490 | 120,223.790 | 11.82% | — | — | — | unresolved |
| 240319-once-279 | 122,273.979 | 10.31% | 27.503 to 27.507 | 0.0004 | 0.000018 | passed |
| 240319-refresh-160 | 122,348.061 | 10.26% | 27.290 to 27.301 | 0.0005 | 0.000014 | passed |

On seed 240317 the refreshed map found a passing design 4,623.409 Da lighter than the one selected with a fixed map. On seed 240318 only the fixed map yielded a confirmed pass. On seed 240319 the fixed map won by just 74.082 Da. No method won on all three starting gears.

The optimizer used 27,155 energy and force evaluations in one pass, excluding fresh verification calls. None of the 108 points lost an original bond or showed an additional contact inside the inner distance limit. The largest torque discrepancy on the nine resolved drawings was 0.067 pN nm. The largest on a blocked drawing exceeded 5,950 pN nm. These are static checks of an isolated follower. We have not measured how much torque this lightweight pair delivers in motion.

## Where does the extra motion come from?

[![Three atomistic drawings at +1,000 pN nm. The starting gear turned 26.970 millidegrees, the lightest pass turned 37.537 and the lighter variant turned 41.650.](../examples/assembly/flex.png)](../examples/assembly/flex.html)

The two variants in the middle and on the right came from the **same** gear on the left. Both still have [direct carbon paths](body-topology.md#where-did-the-spokes-go) from all six spoke sections to the hub. In proposal 434 the lower opening extends farther into the central body. The [maximum number of paths with no shared bonds](bond-routes.md) drops from 48 on the parent to 40 on proposal 296 and 37 on proposal 434. This comparison alone cannot assign the extra 4.11 millidegrees to one feature.

In the [interactive comparison](../examples/assembly/flex.html), try the first reverse load and then the next release. Both variants return close to zero, including the one that went too far under load. Color gives the displacement of each atom from its initial unloaded position in picometers. The scale is common to all three. The optional 80× view multiplies displacement vectors for visibility. No intermediate states were simulated for the display.

Open the file in a local checkout. The [builder](../scripts/workshop/loaded_view.py) checks the three load sequences against the force reports and regenerates the image data from 27 stored equilibria. Positions are rounded to the nearest 0.002 Å for display. Loaded displacements have a rounding error of at most 0.000001 Å per component and released ones at most 0.000000005 Å. The angles and scores use the unrounded data.

```sh
python scripts/workshop/loaded_view.py --original runs/cycle --lighter runs/lighter --verify
```

## How did we check the load?

A [second calculation](../reports/lighter-response-audit.json) put all 1,046,205 position and force records back in the follower’s local order. The largest change in potential energy was below $6 \times 10^{-10}$ eV and the largest change in a force component was below $5 \times 10^{-14}$ eV/Å. Both calculations used the same force field and host. Agreement verifies the bookkeeping even when a solver has reached its travel limit.

The [energy derivative check](../reports/lighter-probes.json) compared holding torque from the forces with estimates from small rotations of the rim at fixed interior positions. Across all 108 points and all four pairs of step sizes, the maximum difference was 0.070 pN nm. With 40 and 20 µrad steps the median difference was 0.0064 and the maximum was 0.029 pN nm.

```sh
python scripts/workshop/check_compliance.py --lighter --states runs/lighter --verify reports/lighter-response-audit.json
python scripts/workshop/torque_probes.py --lighter --states runs/lighter --verify reports/lighter-probes.json
```

## What happened to the three unresolved gears?

Each passed the [wider travel check](compliance.md#what-changed-at-15). The solver ran out of travel before the original gears could reach equilibrium. With more room, all three gears relaxed past the original +500 millidegree limit. All deflections and return errors below are relative to the new equilibrium. The original scores remain unresolved.

| 240318 variant | Unloaded, mdeg | Four deflections, mdeg | Worst return, mdeg | Worst site return, Å |
| --- | ---: | ---: | ---: | ---: |
| Once 456 | +512.517 | 31.893–31.900 | 0.000996 | 0.00000707 |
| Refresh 129 | +656.345 | 31.545–31.556 | 0.000333 | 0.00000874 |
| Refresh 490 | +579.479 | 29.182–29.188 | 0.000710 | 0.00001489 |

The [27 states](../reports/lighter-guard.json) repeated on the Spark. The greatest discrepancy from an applied torque was 0.053 pN nm, rounded up. The energy derivative check agreed with the holding torque to within 0.062 pN nm. Even the lightest of these three pairs weighed 3,597.932 Da more than proposal 296.

```sh
python scripts/workshop/angle_guard.py --lighter --seal 78d930c58a0e07c9015568e1d57ec429c6562f6eb0da97ded643408f1de8c1d9 --check reports/lighter-guard.json
```
