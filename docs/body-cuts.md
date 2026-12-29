# Can we make the same gear pair 10% lighter?

[Changing the teeth alone](shape-budget.md) leaves little room to reduce mass. We kept the S8 driver and the **same H16 teeth** as [Shims](shims.md), then searched for openings through the material between the H16 shaft and its rim. The two searches both found designs below 90% of the **Shims pair’s** mass. That reference already has a cut follower. It weighs less than the two intact drawings.

[![Original H16 center disk, symmetric cutouts and three pairs of different cutouts. Orange atoms mark the newly capped surfaces.](../examples/assembly/body.png)](../examples/assembly/body.html)

[Inspect the three bodies](../examples/assembly/body.html) offline. Choose **Body detail** to isolate the material within 3.3 nm of the axis. The original drawing has six spaces between the central disk and outer ring. The new openings extend those spaces toward the shaft. Orange marks the new hydrogens and their carbon neighbors. The atom centers round to the nearest 0.002 Å for display only.

| H16 body | Finished pair, Da | Saving | Follower atoms | Removed C | Added H | Graph conductance | Independent edge paths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shims reference | 136,335.168 | 0% | 11,274 | 0 | 0 | 3.888 | 48 |
| Regular openings | 122,569.712 | 10.10% | 10,018 | 1,136 | 312 | 3.457 | 48 |
| Varied openings | 122,686.300 | 10.01% | 10,090 | 1,132 | 340 | 3.425 | 48 |

The regular design retained slightly more connectivity at a slightly lower mass. The varied one moved its center of mass laterally by 0.0056 Å against 0.0443 Å for the regular one. A single search can miss good shapes. Neither measure establishes that a gear works. The numbers in the table are from a [geometry search](../reports/body-search.json) using no language model or motion labels.

## What evolved?

Start with Tom Moore’s [S8 and H16 drawings](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) and apply [tooth mask 963](two-drives.md#how-much-can-the-teeth-change) to H16. Propose straight openings parallel to the shaft in the annulus from 12 to 30 Å. Only remove carbon centers strictly inside this region. Leave every atom at radii up to 10 Å and from 32 Å out untouched, including the original hydrogen sites.

The [cutting code](../src/nanollm/workshop/body_cuts.py) converts each opening to a set of carbon sites. Remove retained carbons with fewer than two carbon neighbors where permitted. At the protected edge restore their neighbors instead. Restore any deleted site toward which two new caps would converge. Repeat until stable. Reject cycles or a failure to settle within 64 passes. This gives faceted openings even for a circular proposal.

Delete attached hydrogens and cap each exposed carbon bond with one hydrogen at 1.095 Å in the original direction. Recheck the degree of every site, connectedness, nearest carbons and cap clearances. Reject a lateral shift in the center of mass above 0.05 Å. Count all new hydrogens in the budget.

### Why use a graph score?

Place a value of one on carbon sites within 10 Å of the axis and zero at or beyond 40 Å. Give each intermediate carbon the average value of its carbon neighbors. Sum the differences along bonds leaving the inner region. This is the effective conductance of a network with unit weight on each C–C edge. It favors many short paths. The score ignores bond angles, directions, strain and the actual force law.

A separate check counts paths from the shaft to the rim that share no edge. Every finalist has 48, including the original. They can share atoms, and counting them alone cannot distinguish the three bodies. No electrical property of diamond is being estimated.

### How fair is the comparison?

We explored simple circles on the public drawing to locate the editable region. The shared starting grid then tried 512 proposals with six through nine circular openings, 16 orientations and eight radii. Of these, 93 passed the geometry and mass checks. The best had six openings and scored 3.166 on the graph.

Starting with this population, each search made 512 more proposals. At every step pick a parent uniformly from the best twelve eligible distinct cuts. Keep the higher conductance, breaking ties by lower pair mass then earlier proposal. Both use seed 240317. The random choices can differ once their search paths diverge.

- **Varied openings** can change position, distance from the shaft, both ellipse semiaxes and tilt. For even counts apply the same change to the opposite opening. The selected drawing has three different pairs. There were 311 new eligible shapes.
- **Regular openings** keep the same circles equally spaced. Change the common distance, radius and orientation. The selected drawing has six equal circular guides. There were 206 new eligible shapes.

We added the matched regular search after seeing the graph score of the varied design and before either mechanical check. Both start with the same 93 shapes. Their proposal budgets match. A larger family of shapes gives more ways to spend that budget, with no guarantee that the best design found will improve.

## Two mechanical checks

We fixed these three geometries before running either comparison. Use all three even if their ordering changes. These are exploratory practice examples for the [future benchmark](../project-design.md#what-belongs-in-the-benchmark). Keep them separate from any new held-out model scores.

1. **Twist the body.** In the isolated H16 follower hold sites within 10 Å of the shaft fixed. Hold the rim from 40 Å out at the drawing and then at ±0.1° and ±0.2° about z. Let the other atoms relax using the pinned LAMMPS AIREBO model with free boundaries. Compare the resisting torque difference between the two signs per radian and the corresponding energy curvature. A larger slope indicates more stiffness in this fixture. Report convergence and close contacts. It does not establish strength, service life or elastic recovery in operation.
2. **Drive the same load.** At the nominal Shims E mounting, try all eight starting teeth, both signs, at speed and from rest under both drives. Use 81.5 Å spacing, −5.75 Å axial offset, register 5, 42 ps per pitch and 925 pN nm nominal load with no installation errors. Use the [same pass checks](two-drives.md#what-counts-as-a-win) over 16 pitches at maximum steps of 5 and 1.25 fs. Compare the 64 decisions at each step for each machine. These are rigid simulations with the new moments of inertia. All edited atoms remain beyond the interaction range of the opposing rotor at this spacing. The shafts cannot flex or come loose.

## Reproduce the geometry

From a checkout with the base package, the following command regenerates the entire search on one CPU. Omit `--history` to skip the per-proposal export.

```sh
python scripts/workshop/body_search.py --verify reports/body-search.json --history history.json
```

The report gives the hash of the compact history file, counts of rejection reasons and the parents of improving designs. The first 512 entries are shared. Entries 512–1023 belong to the varied search and 1024–1535 to the regular one. The `circular` record gives the best shared seed, `ring` the final regular control and `selected` the final varied design. Slots list the angular position in thousandths of a degree, distance from the shaft and both semiaxes in hundredths of an Å, then tilt in degrees from the local radial direction.

```python
import json
from pathlib import Path
from nanollm.workshop.body_cuts import recover

report = json.loads(Path("reports/body-search.json").read_bytes())
for label in ("reference", "ring", "selected"):
    driver, follower = recover(report, label)
    print(label, len(follower.atoms), follower.inertia)
```

The returned parts contain coordinates in Å, atomic numbers and zero-based bonds. Keep the [source license](../third_party/Diamond_Machine_Parts.LICENSE) with any export. The original CAD and the [earlier tooth inventory](shape-budget.md) remain unchanged.
