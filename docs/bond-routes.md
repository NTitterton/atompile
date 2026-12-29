# How many separate routes connect the hub to the spokes?

The [three gears under load](lighter-gears.md#where-does-the-extra-motion-come-from) all retain a connection to each of six spokes. A single path through a thin neck counts just as much in that test as a broad connection. How many paths could run through at once without sharing a bond? What if they cannot even share a carbon atom?

[![The starting gear, the lightest pass and a lighter design with thinner spokes. Colors give the motion of atoms under the first load.](../examples/assembly/flex.png)](../examples/assembly/flex.html)

| Gear | Pair, Da | Separate bonds | Separate sites | Largest deflection, mdeg | Original verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Updated 240317 | 122,698 | 48 | 48 | 26.974 | Pass |
| Refresh 296 | 115,154 | 40 | 39 | 37.550 | Pass |
| Refresh 434 | 113,514 | 37 | 37 | 41.687 | Too flexible |

**The middle gear can carry 40 routes if some share sites.** Requiring every route to use its own set of carbon atoms reduces that number by one. On the last gear both counts fall to 37. The deflection rose past the upper limit of 40 millidegrees. The paths describe the bond graph of each drawing before relaxation. The deflections are separate AIREBO measurements.

## What do the counts tell us?

There is no universal threshold here. Among the gears with **48** site-disjoint paths, the reference bent by at most 18.816 millidegrees, below the specified minimum of 20. The regular openings bent by up to 32.007, within range. The first variable openings bent by up to 41.637, too far. A count ignores the directions and lengths of the paths, the shape of their surroundings and the interactions between atoms.

We asked this question after seeing the load tests. We first computed both counts on the earlier drawings including the intact stock and the twelve lighter designs. The [certificates](../reports/bond-routes.json) cover the 23 followers with load and release measurements. The four that hit the initial solver guard retain their original unresolved scores. See [the larger travel limit](compliance.md#what-changed-at-15) separately.

## How to verify a count

Take the actual carbon bonds within 36 Å of the axis, excluding any connection through the outside of the wheel. The start set contains 1,587 carbon sites within 10 Å. The end set contains 144 sites at radii of 32–36 Å in six spoke sections. Each path follows consecutive bonds between these sets. Sites use the finished follower's zero-based atom order, before the simulator reordered them.

1. For the bond count, give every carbon bond one unit of capacity. For the site count, split each atom into an entrance and exit joined by an edge of capacity one. In the latter problem the limit applies to end sites too. Solve both [flow problems](../src/nanollm/workshop/bond_routes.py) with integer capacities.
2. The listed paths show the count is **attainable**. Check every index, consecutive bond and endpoint. Across paths, no counted resource may appear twice. A bond traversed backwards still counts as the same bond.
3. The listed cut gives the **upper bound**. Remove exactly that many bonds or sites in memory. A [separate traversal](../src/atompile/bond_routes.py) starting from every remaining hub atom must reach none of the spoke ends. Every original path needed at least one cut item and disjoint paths cannot share one. The two bounds coincide.

A minimum cut can be nonunique. Its members need not be the first bonds that would break in an actual gear. No bonds have been removed from the mechanical tests.

```sh
python scripts/workshop/check_routes.py --check
python scripts/workshop/check_routes.py --verify
```

The first command only verifies the supplied paths and cuts on rebuilt drawings. The second repeats the flow calculations and requires the same certificates. All 1,992 routes passed the checks on the Spark. We also compared both flow problems with exhaustive enumeration on 36 small graphs.
