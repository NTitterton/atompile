# Which gear fits?

Give the [catalog](../scripts/workshop/machine_catalog.py) a moving mass, a space limit and a job. Ask for the highest delivered torque, the highest brake power, the lightest pair or the smallest follower. You can also require the isolated follower to flex and return. Each candidate has to meet every requirement at **one mounting and one brake setting**.

These are simulated outcomes for a finite set of drawings. They can tell you whether a measured gear meets a brief and which tested alternatives do better. The [practice benchmark](machine-practice.md) asks players to make some of those decisions without seeing all the outcomes.

[![The S8 driver in blue beside spring-varied in orange, with irregular openings around its hub.](../examples/assembly/spring-varied.png)](../examples/assembly/limits.html)

[Open the comparison offline](../examples/assembly/limits.html). Download the file and open it in a browser. Set limits, inspect passing and excluded shapes, tilt the assembly or cut it at each wheel’s midplane. The picture uses the nominal pose before launch. The marks on the curves trace swept radii. A score is based on the entire run.

## Try a mass limit

Allow 90% of the [Shims](shims.md) reference mass. Require a prescribed-speed drive, the original static compliance test and at least 1,100 pN nm delivered. Which assembly weighs least?

From a checkout, use Python 3.11 or newer. The reader only uses the standard library. No model, downloads or simulation needed.

```sh
export PYTHONPATH=src
catalog=scripts/workshop/machine_catalog.py
python "$catalog" --lineup five --service speed --compliant --goal mass \
    --mass-da 122701.6512 --diameter-nm 10.852 --min-torque 1100
```

Five shapes qualify in [Five Loads](five-loads.md). The lightest is **spring-varied**, a 122,318.586 Da pair. All five qualified at the 1,200 pN nm brake setting. Switch the goal to power and **ring** comes first. The margins are tiny. These rankings tell us how the chosen simulator sorted the designs. Treat the engineering difference as unresolved.

| Follower | Pair mass, Da | Lowest mean torque, pN nm | Lowest mean brake power, nW | Highest counted input, eV |
| --- | ---: | ---: | ---: | ---: |
| spring-varied | 122,318.586 | 1,141.3888 | 12.6079 | 75.276 |
| ring | 122,569.712 | 1,141.3860 | 12.6152 | 75.265 |
| updated-240319 | 122,662.363 | 1,141.3883 | 12.6090 | 75.282 |
| updated-240318 | 122,668.411 | 1,141.3875 | 12.6112 | 75.281 |
| updated-240317 | 122,698.396 | 1,141.3881 | 12.6098 | 75.283 |

## Why does easing the brake eliminate every design?

```sh
python "$catalog" --lineup five --mass-da 122701.6512 --compliant --brake 925
```

Even after removing the minimum torque requirement, none qualify. The best of the five reached **31 of 32 starts** on both timesteps. All five worked at both neighboring brake settings. Small changes can move the first contact across a [launch boundary](brake-margin.md). The reader only ranks measured settings.

## What do the limits mean?

- `--mass-da` counts both gears and their hydrogen caps. Shafts, bearings, housing and motor are external. `--width-nm` limits the combined width along the line joining the axes. `--diameter-nm` limits the follower. Sizes use the full sweep of atom centers. Add clearance for atomic radii and a housing separately. Unrounded numbers decide eligibility.
- `--service speed` prescribes driver speed with no peak motor torque constraint. `--service torque` applies constant input torque at half the nominal brake setting. `--service both` needs the same drawing, brake and mount to pass both. The 80 eV input cap applies to each launch. Each motor must pass 32 starts at **both** integration steps.
- `--brake` fixes nominal resistance at the target output speed. `--min-torque` checks the lowest measured **mean** opposing torque. `--goal power` ranks by the minimum brake work per unit time. The extrema can occur on different launches. [Fluctuations in speed](brake.md) can increase dissipated power.
- `--service flex` asks only for the [original isolated elastic test](compliance.md). `--compliant` adds that separate requirement to a rigid motion search. Neither tests a working gear under deformation. Keep failed, numerically unresolved and unmeasured results separate. The [wider solver check](compliance.md#what-changed-at-15) for spring-ring does not replace the original ruling.

Use `--goal mass` or `--goal diameter` to minimize. Among equal primary scores prefer lower mass, then smaller diameter, higher torque, narrower assembly, name and lower nominal brake. Report the best setting per shape and count ties before those secondary choices. Use `--json` for every qualifying shape, all source hashes and the number of measured alternatives.

## Reuse the results

```python
from atompile.machine_catalog import catalog, screen

data = catalog(lineup="five")
both = screen(data, service="both")
assert both["best_passing_starts"] == 58 and both["ranked"] == []
small = screen(data, service="flex", goal="diameter")
assert small["tied_at_best"] == 5
print(small["ranked"][0])
```

The [reader](../src/atompile/machine_catalog.py) pins the [drawings](../reports/five-loads-plan.json), [launch scores](../reports/five-loads.json) and [elastic verdicts](../reports/compliance.json). Five Loads measures 12 shapes at one spacing and five brake settings. Each of the 60 settings covers 64 starts at two step sizes, or 7,680 launches. The [geometry tables](gear-bodies.md) provide the atom lists and individual launch records.

## Rebuild the comparison

Use the [project environment](../AGENTS.md#checks) for this step. Rebuild each body and check the atom and bond digests, pair mass, swept box and shaft placement. The [drawing script](../scripts/workshop/limits.py) rounds positions to 0.002 Å for display and stores a mask of occupied sites for each follower. The numerical comparison reads the unrounded study measurements. Tom Moore’s license travels with the rendered page.

```sh
python scripts/workshop/limits.py --verify
```

## Try the smaller followers

The default combines [Five Loads](five-loads.md), [Small Rim](small-rim.md) and [Compact Drive](compact-drive.md). Across **53 shapes** there are 92 distinct combinations of shape and shaft spacing and 140 measured brake settings across those combinations. The original reference and ring appear in two studies. The reader checks them for exact agreement before counting them once. That leaves 17,920 simulated launches including both timesteps.

Only the nominal **925 pN nm** setting covers all 92 mountings. Use it to hold the brake fixed while comparing all three studies.

```sh
python "$catalog" --service flex --goal mass --diameter-nm 10.416
python "$catalog" --service speed --goal mass --brake 925
python "$catalog" --service speed --goal mass --brake 925 --compliant
```

| Requirement | Qualifying shapes | Lightest qualifying pair | Mass (Da) |
| --- | ---: | --- | ---: |
| Flex with follower diameter up to 10.416 nm | 19 | CD | 112,412.754 |
| All speed starts at 925 pN nm | 3 | 972.240317-refresh-434 | 113,866.510 |
| All speed starts at 925 pN nm and flex | 0 | None | — |

The lightest speed pass here used the closer 7.932 nm mounting. It failed the static test. One other speed pass failed the same test and one had an unresolved static result. The 25 shapes with a verified static pass had 44 mountings to try at this setting. Their best result was 31 of 32 starts. Across **all** tested brake settings five pass both flex and prescribed speed. None of the 53 passes every constant-torque start in any one setting. The study still has one static case unresolved and one unmeasured.

[![At the closer spacing the short-toothed CD wheel meshes with the blue driver. The view is tilted to show the openings.](../examples/assembly/compact-cd.png)](../examples/assembly/limits.html)

In the [offline comparison](../examples/assembly/limits.html), select **Flex only** and **Lightest pair** to see CD. Switch to **Driven speed**, leave flex required and set the brake to 925. Then remove the flex requirement. The default mass limit excludes the heavier reference. Clear that limit to see all three speed passes.
