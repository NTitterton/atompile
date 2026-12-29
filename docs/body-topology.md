# Can a gear body evolve without a template?

The [previous search](body-response.md) let a designer move and stretch a small number of ellipses. The next experiment starts from the same stock and no proposed openings. It can remove any of the 3,100 allowed carbon atoms in three dimensions. It can make a hole, widen an existing gap or thin a surface. Nothing specifies a rib count, symmetry or a preferred appearance.

**When deciding which atoms to remove next, does it help to recalculate how deformation travels through the remaining body?** Compare two searches that use the same number of proposals, same starting drawing, same stiffness objective and same acceptance checks.

- **Fixed map** ranks sites by how much spring energy they carry in the original drawing. The ranking field stays fixed for each smoothing setting.
- **Updated map** recomputes this field on the individual parent before each new cut.

In both searches we solve for the response of every new valid design before it can become a parent or a finalist. Only the guide to *where* to cut differs. The model of stiffness is the [carbon spring network](body-response.md#what-the-score-means). No language model or atomistic stiffness result enters this search.

## What counts?

Use the same 90% mass cap on the finished S8–H16 pair, including all hydrogen, and the same target of 80% retention of H16 stiffness at ±0.1°. The baseline is the [Shims pair](body-cuts.md). Keep the shaft, teeth, cap and center-of-mass constraints from the earlier experiment. Compare with the two ellipse searches as context. They used different starting pools and edits, so the controlled comparison here is **updated versus fixed**.

Use three seeds, 240317, 240318 and 240319. Each arm gets **512 proposals per seed**, counting invalid and repeated attempts. Retain the valid design with the highest spring score under the cap, breaking ties by lower mass and then earlier proposal. Record a miss if the search finds none. Publish all six choices before testing any of them with the same [five-angle static AIREBO protocol](body-cuts.md#what-did-the-lighter-body-cost-in-stiffness). Report every result by seed. Treat missing and unresolved measurements separately. The paired comparison is descriptive. Three searches on one drawing cannot establish generality.

This is an exploratory study. We previously tried ranking the original sites once, several smoothing widths, incremental cuts and different boundary repairs to see which could produce complete shapes. We also ran short prefixes to check rejection rates and resource use. These trials informed the method. The mechanical checks use only the choices recorded by the full searches. The [Rebuild study](rebuild.md) has separate parts and unaffected test sets.

## From a network to a new drawing

1. Solve for a small twist. Divide the weighted squared length change of each link equally between its two ends. Carry each share back to the atom’s index on the original drawing. This local number is a guide to where a cut might be cheap. It cannot predict the actual loss when another path has to carry the load.
2. Average these numbers within three Gaussian widths, using a width of 2.5, 3.5 or 4.25 Å. Scale axial distances by 0, 1 or 1.5 before averaging. The zero setting allows the two faces to share information, while the others distinguish their depths. Use the log of this local mean. On the updated map, omit sites that are no longer present.
3. Aim for 112 to 303 new deletions, reducing the target near the mass limit. Tilt the ranking field in x and y to balance the proposed cut. Try up to 50 shifts and keep the one with the smallest lateral first moment of the removed carbons. This is approximate. The real mass test uses every atom, including caps.
4. Expand the proposed set until no remaining editable carbon has fewer than two carbon neighbors. Then restore newly deleted sites facing multiple caps or needed by weak neighbors. Never undo a parent’s accepted deletion. The [boundary algorithm](../src/nanollm/workshop/body_topology.py) allows 64 passes in each direction. Reject a failure, a duplicate, or a cut that does not save mass. Apply the same [chemical and geometric checks](body-cuts.md#what-evolved) to the result.
5. Keep up to four parents per percentage point of mass saved. Rank them by the fraction of original spring score retained plus twice the fraction of pair mass saved. This gives equal value to the original and a design at the 90% mass and 80% stiffness targets. Every other attempt draws uniformly from the furthest occupied band. The others choose a band uniformly, then a parent uniformly. Stop expanding a design once it reaches the cap.

Each attempt consumes the same five random draws for band, parent, smoothing width, axial scale and size of the edit. The two search paths can diverge when they produce different geometries or reject different attempts. The [runner](../scripts/workshop/thin_body.py) records the parent, requested and realized carbon IDs, rejection reason or spring score and the whole sequence leading to each choice. All IDs are zero-based on the already tooth-edited H16. Seeds and arms have separate proposal indices.

## Six designs selected for the twist test

Recomputing the spring energy after each cut produced a predicted stiffness near 79% on all three searches. Keeping the map fixed gave about 54%. The highest prediction, 79.09%, still falls short of the 80% target. The [six drawings](../reports/body-topology.json) and [test code](../scripts/workshop/check_topology.py) are fixed before seeing their atomistic responses.

| Map | Seed | Proposal | Cuts on path | Removed C | Added H | Pair mass, Da | Predicted stiffness retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 240317 | 244 | 9 | 1,134 | 358 | 122,636.070 | 54.84% |
| Updated | 240317 | 481 | 9 | 1,132 | 386 | 122,698.396 | 78.68% |
| Fixed | 240318 | 460 | 10 | 1,148 | 354 | 122,451.788 | 54.13% |
| Updated | 240318 | 446 | 12 | 1,135 | 415 | 122,668.411 | 79.09% |
| Fixed | 240319 | 382 | 9 | 1,134 | 360 | 122,640.102 | 54.68% |
| Updated | 240319 | 492 | 13 | 1,135 | 395 | 122,662.363 | 78.52% |

All six use less than the 122,701.6512 Da limit. At each seed the updated design is a little heavier, by 22 to 217 Da. The updated designs have 48 edge-disjoint carbon paths from shaft to rim, the same count as the starting gear. The three fixed designs have 32 each. Counting paths misses the loss of stiffness even when all 48 paths remain.

There were 260 eligible designs on the fixed maps and 205 on the updated maps. Of 1,536 attempts per method, the lateral balance check rejected 298 and 581, respectively. The 240317 updated search reached the mass target on only six distinct proposals. Across both methods there were 767 intermediate designs still above the mass limit, 863 repeated proposals and 98 cuts that left the parent unchanged. All 1,232 accepted proposals had a spring solution. Different runs can reach the same drawing.

## Reproduce the selected atom sets

Use the base Python package from the checkout. `--check` checks parent choices, mass bands, edit histories and the six winners against the [public data](../reports/body-paths.json.gz). `--verify` repeats all 3,072 proposals including every spring solve.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/thin_body.py --check reports/body-topology.json --history reports/body-paths.json.gz
python scripts/workshop/thin_body.py --verify reports/body-topology.json --history reports/body-paths.json.gz
```

```python
import json
from pathlib import Path
from nanollm.workshop.body_topology import recover

doc = json.loads(Path("reports/body-topology.json").read_bytes())
driver, follower = recover(doc, "updated", 240317)
print(len(follower.atoms), len(follower.bonds), follower.inertia)
```

The arrays include hydrogens. Each bond joins two zero-based site indices on its own finished rotor. Keep [the original CAD license](../third_party/Diamond_Machine_Parts.LICENSE) with exports.
