# Where can a compliant gear lose weight?

What would a gear look like if you could keep only the carbon that helps it carry a load? Start with the same 16-tooth follower. Make two [design searches](../configs/load-paths.json) compete. One can change the size, location and number of regular openings. The other can remove and restore individual carbon sites at different depths. The challenge for both is to make a light gear whose response stays within the specified range as the load moves around it.

[![Four atomic drawings and the regions cut from each. Free cuts form twelve nearly evenly spaced groups at 94% mass and nine less regular groups at 92%.](../examples/assembly/paths.png)](../examples/assembly/paths.html)

[Compare all ten drawings](../examples/assembly/paths.html) or [open the full image](../examples/assembly/paths.png). The upper row shows the finished carbon lattice. Below, color shows the material removed. The same mass limit can produce different actual masses. The image shows spring estimates. The page includes the [atomistic results](#which-gear-was-lightest-after-the-load-test).

## Same score, different edits

Use the 136,335.168 Da S8–H16 pair from [Opposed Loads](opposed-loads.md). Keep the teeth, shaft and swept dimensions unchanged. Limit the new mass to 98%, 96%, 94%, 92% or 90% of the original pair. Include every carbon and hydrogen in both parts. Only the follower is present in the static load test.

Give each method **384 attempts on each of three seeds**. Measure the weakest of four spring stiffnesses, each for a different pair of opposing sectors. Seek the **largest minimum** under each mass cap. A proposal can qualify for more than one cap. Enforce the original [geometry and chemistry checks](body-cuts.md#what-evolved) on each candidate. Count invalid cuts, duplicates and numerical stops as attempts. Run time and the number of solvable designs can differ.

| Constraint | Repeated openings | Free cuts |
| --- | --- | --- |
| Shape | Four to twelve identical circles with equal angular spacing | Any subset of 3,100 editable carbon sites |
| Depth | Remove through the body | The two faces can differ |
| New proposals | Start a ring or vary its radius, distance from the shaft and phase. A restart can also change the count. | Make an additional cut, or reconsider sites on the surfaces of earlier cuts |
| Balance | Rebuild the caps, then test the mass center | Adjust the requested cuts toward balance, rebuild the caps, then test the mass center |

The circles specify which carbon sites to remove initially. Atoms are discrete, and the [boundary corrections](../src/nanollm/workshop/body_cuts.py) change the openings. A circular proposal does not guarantee identical finished holes. Free cuts can recover a regular pattern. The two methods have different information and edits. This experiment can compare the search methods, but cannot isolate the effect of symmetry alone.

## What makes a site worth keeping?

Hold the hub fixed. Model the carbon bonds as springs of unit stiffness. Add a spring one quarter as stiff between each pair of carbons two bonds apart. Apply a unit torque, split equally between sectors 0 and 4. Repeat with sectors 1 and 5, 2 and 6, and 3 and 7. Let each loading direction have a displacement $C_i$ along its applied force. At unit torque this is the compliance. $1/C_i$ is the corresponding stiffness.

Consider weakening all the springs that would disappear with a particular carbon. Under a fixed load, the first-order increase in compliance per unit fractional weakening is the sum of stiffness times squared extension for those springs. Consider **three** ways a site can matter.

1. One end of a direct bond.
2. One end of a second-neighbor spring.
3. The only bridge connecting the two ends of a second-neighbor spring.

In the original drawing, 36 of 36,598 second-neighbor pairs have **two** such bridges. All are outside the region open to editing. For the others, measuring only the forces at a spring’s endpoints can miss the effect of removing a bridge. The [calculation](../src/nanollm/workshop/load_paths.py) checks the paths on every drawing. We checked the predicted change by actually weakening the relevant springs at a highly loaded carbon and solving again at two small increments.

To combine the four directions, use the derivative of $\log((\sum_i C_i^8)^{1/8})$. Each direction contributes its fractional increase in compliance with weight $C_i^8/\sum_j C_j^8$. The more compliant directions therefore have more say over **where to cut**. The final score uses the actual weakest direction after the edit. Removing a region is a large, discrete change. A derivative alone does not give the new response.

## How a cut grows or shrinks

Smooth the site scores using the [existing spatial windows](body-topology.md#from-a-network-to-a-new-drawing) and work with their logarithms. These windows can average across both faces or distinguish them. In a fresh cut, remove sites with low values, adjusting for balance. In 35% of requests, allow restoration if the parent has holes. Reestimate importance at old gaps from nearby retained atoms, and give previously deleted sites a bias of 0, 0.15, 0.4 or 0.8 toward staying empty. A site near a heavily loaded edge can reappear. Rebuild all boundary bonds and hydrogen caps.

After each successful proposal, the [search](../src/nanollm/workshop/path_search.py) keeps up to four parents per percentage point of mass saved. The requested saving cycles through 2, 4, 6, 8 and 10% in a permuted order. Actual savings determine eligibility. At each limit rank the eligible bodies by the weakest stiffness rounded to eight decimals, then by smaller mass, lower seed and earlier attempt. Report each seed separately and nominate one overall winner per target and method.

## What will count as a working shape?

Freeze all nominees before the atomistic test. Recheck their four spring values with a separate calculation. Rotate the force locations by one tooth for an additional spring comparison. Those shifted loads have no influence on selection.

Test each distinct nominee using [the same four pairs of sectors](opposed-loads.md#try-all-four-directions), in both senses, with the original serial AIREBO calculation. Require 20–40 millidegrees of response at 1,000 pN nm and recovery after every load. Recheck every coordinate and force in a second run. Compare the lightest passing pairs by method. The eight-way spread and the shifted spring comparison are diagnostics. Report all misses. A shape that works at rest still needs to transmit power while turning.

These are public practice designs. The earlier spring comparison of four familiar bodies informed this experiment. We ran 24 proposals per arm from seed 240417 to check feasibility. The free cuts gave 19 distinct measured candidates and the regular openings gave eight. These attempts count toward the final budget. We set the method before seeing any of these new bodies in the atomistic test.

A companion [service test](service-loads.md) uses these same ten nominees at three separate torque levels. It sets the loads on two familiar drawings and checks whether the lightest design works throughout the grid.

## Repeat the searches

Use the [research checkout](../AGENTS.md#checks) and the [Opposed Loads receipt](../reports/opposed-loads-plan.json). Point `SEARCH` to a new directory. Fix the BLAS thread count for the independent comparisons. The second pass reverses the order of search jobs while retaining each seed’s own mutation history. Run `pack --record` on a checkout with new report destinations or `pack --verify` to compare against released reports.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
script=scripts/workshop/path_search.py
python "$script" search --workers 2 --root "$SEARCH"
python "$script" repeat --workers 2 --root "$SEARCH"
python "$script" pack --verify --root "$SEARCH"
python "$script" check
```

The last command recovers the selection and solves for the nominated bodies from the published histories. It skips the evolutionary search.

## Score the load and release trials

For each method, count a physical body once even if several mass limits selected the same design. If several passing gears tie for the lowest mass, retain them all. Record an empty category when none passes. Keep the two entries for each cap side by side. The table of differences uses free cuts minus repeated openings. A positive value for stiffness favors free cuts. A smaller deflection helps only if the gear still reaches the bottom of the prescribed band.

After the nominations are fixed, set `LIBRARY` to the same serial build as [Opposed Loads](opposed-loads.md#reproduce-the-test) and `STATES` to a different, fresh directory. Use `pack --record` only for a fresh result. The last command can also score released observations directly.

```sh
script=scripts/workshop/path_trials.py
plan=$(sha256sum reports/load-paths-plan.json | cut -d' ' -f1)
for pass in measure repeat
do
  python "$script" "$pass" --plan "$plan" --root "$STATES" --library "$LIBRARY" --workers 2
done
python "$script" pack --verify --root "$STATES" --plan "$plan"
python "$script" check --plan "$plan"
```


## Which shapes reached the atomistic test?

**Free cuts yielded the stiffer gear at four mass limits.** At the tightest limit the pattern of four openings led instead. The gap between 92% and 90% is especially large in the free search. With a budget that tight, only two of the three seeds found an admissible body. This is a result about a limited search, not a physical limit on what a shape can do.

Here and in the [nomination record](../reports/load-paths-plan.json), stiffness means the minimum over four opposing loads in the carbon spring calculation, in Å² at unit direct spring stiffness. The final two columns turn each load by one tooth after selection and compare the same shapes. Pair masses in Da include both rotors and their caps.

| Mass limit | Regular mass | Free mass | Regular stiffness | Free stiffness | Regular, shifted | Free, shifted |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 98% | 132,154.344 | 133,564.574 | 278.97 | 285.33 | 269.46 | 274.46 |
| 96% | 130,548.392 | 130,736.706 | 261.60 | 279.02 | 253.54 | 269.30 |
| 94% | 127,773.596 | 128,132.420 | 241.56 | 272.23 | 232.85 | 262.63 |
| 92% | 124,663.512 | 125,077.509 | 204.39 | 258.30 | 201.07 | 249.61 |
| 90% | 122,328.156 | 122,592.568 | 174.13 | 150.45 | 169.83 | 151.65 |

All five of the free designs use more of their allowance. Does the lead survive if we give the free search only the mass **actually used** by the regular winner? Recheck the [full histories](../reports/load-paths-search.json.gz) without changing any nominations.

| Limit | Eligible free trials | Best free seed and attempt | Pair mass, Da | Stiffness | Change from regular |
| ---: | ---: | --- | ---: | ---: | ---: |
| 98% | 238 | 240417, 233 | 131,901.688 | 282.26 | +1.18% |
| 96% | 176 | 240417, 345 | 130,406.446 | 278.60 | +6.50% |
| 94% | 74 | 240419, 321 | 127,768.058 | 271.40 | +12.35% |
| 92% | 14 | 240417, 314 | 124,432.777 | 242.01 | +18.41% |
| 90% | 0 | — | — | — | — |

At 94%, just 5.538 Da separates the two masses. At 92%, the free lead falls from 26.38% to 18.41%. These are additional comparisons using only the spring estimates. Each attempt number is the zero-based `id` within a seed. The search measured 466 free trials and 652 regular trials out of 1,152 attempts each. After combining seeds there were 428 distinct free bodies and 650 regular ones. The free search lost 331 attempts to repeats within a seed, compared with five for regular openings.

```python
import gzip
import json

with open("reports/load-paths-plan.json") as stream:
    plan = json.load(stream)
with gzip.open("reports/load-paths-search.json.gz") as stream:
    runs = json.load(stream)

free = [row for run in runs.values() if run["arm"] == "free"
        for row in run["rows"] if row["status"] == "measured"]
for saving in ("2", "4", "6", "8", "10"):
    ring = plan["nominees"][plan["slots"]["ring"][saving]["tag"]]
    fits = [r for r in free if r["mass_mDa"] <= ring["mass_mDa"]]
    if fits:
        best = max(fits, key=lambda r: (min(r["k_A2"]), -r["mass_mDa"],
                                        -r["seed"], -r["id"]))
        change = 100 * (min(best["k_A2"]) / min(ring["k_A2"]) - 1)
        print(saving, len(fits), best["seed"], best["id"], round(change, 2))
    else:
        print(saving, 0)
```

Both Spark runs reproduced every proposal and all ten distinct selections. The [scorer](../src/atompile/path_results.py) was fixed before the first atomistic measurements. A higher spring score alone cannot tell us whether the gear bends by the right amount.

## Did a repeating shape emerge on its own?

**Sometimes.** At 94% of the starting mass, the free search made twelve nearly evenly spaced cuts. Their centers were 26.68° to 31.70° apart. A perfect twelvefold pattern would give 30°. It alternated between long, narrow cuts along the sides of the original hexagon and more compact cuts near its corners. At 92%, some cuts ran together. The nine groups ranged from 64 to 219 carbon sites each. The largest gap between centers was more than twice the smallest.

Count a region by connecting deleted carbon atoms along the bonds present before the cut. An opening into an existing gap counts as a region just as an enclosed hole does. Compute angles from the centers of the removed atoms, giving each carbon equal weight. Measure the gap to the next center around the shaft and include the gap across zero degrees. The [full record](../reports/path-openings.json) gives original site IDs, region centers and every gap.

| Limit | Regular regions | Gaps between centers | Free regions | Gaps between centers |
| ---: | ---: | ---: | ---: | ---: |
| 98% | 6 | 56.38–62.17° | 6 | 55.89–65.10° |
| 96% | 4 | 89.38–90.61° | 12 | 26.61–34.07° |
| 94% | 4 | 89.68–90.22° | 12 | 26.68–31.70° |
| 92% | 6 | 59.26–60.46° | 9 | 28.78–62.90° |
| 90% | 4 | 88.71–91.01° | 8 | 29.69–72.05° |

The free search could change one face independently. **Every one of the 71 regions across both methods reached both sides** by a surface-site test. On each side we require a deleted carbon in that half of the original gear whose attached hydrogen lay farther out along the axial coordinate. This is a connectivity test on removed sites. It gives no minimum clearance for an object moving through the finished opening.

The sixfold hub, sixteen teeth, four load directions, smoothing rules and balance check all favor structure. Separating the influence of symmetry from the number and location of the cuts would require a new comparison. These ten drawings show how much regularity survived under each mass limit.

### Open a drawing as atoms

Save [the comparison page](../examples/assembly/paths.html), open it locally and choose a mass limit. Switch to **Removed sites** to see the groups. Compare the faces and edges of both designs. **Save XYZ** exports the actual follower with all attached hydrogen atoms even if they are hidden in the view. Use the carbon digest in the file’s second line to look up the [nomination](../reports/load-paths-plan.json) and rebuild the bonds and matched driver with the search code. The page includes pre-relaxation coordinates. Its [builder](../scripts/workshop/path_view.py) verifies the carbon and hydrogen inventories and all bonds without relying on the rendered image.

```sh
python scripts/workshop/path_view.py --scores --verify
```

## Which gear was lightest after the load test?

**The nine irregular openings won on mass.** Together with the unchanged driver, that gear weighed 125,077.509 Da. The lightest passing regular design weighed 127,773.596 Da. Free cuts saved 2,696.087 Da (2.11%) relative to that regular body and 8.26% relative to the original solid pair. Each method supplied two of the four passing drawings.

The [load record](../reports/load-paths.json) gives the rotation along each opposing pair of forces in millidegrees. The table gives its range when all eight signed loads were valid. A pass requires 20–40 millidegrees and a successful return to zero on every trial. A dash marks at least one invalid load. Failed trials count against a design even when the other readings look good.

| Mass limit | Regular range | Passed | Free range | Passed |
| ---: | ---: | ---: | ---: | ---: |
| 98% | — | 6/8 | — | 0/8 |
| 96% | 31.34–33.87 | **8/8** | 28.75–31.49 | **8/8** |
| 94% | 33.94–36.44 | **8/8** | — | 4/8 |
| 92% | 40.70–43.69 | 0/8 | 31.34–34.32 | **8/8** |
| 90% | 46.83–49.85 | 0/8 | 44.83–54.86 | 0/8 |

The reason for failure changes with the mass limit. At 94% the nearly regular free design bent within range on seven valid trials but returned on just four. At 92% both shapes returned on every trial. The circular cuts allowed too much motion even in the most favorable direction. Spreading the same torque across the whole rim would have missed that failure, with the larger of the two readings only 37.61 millidegrees. At 90% both designs were too flexible in both senses on every axis.

On the Spark we reproduced all 208 saved states in reverse trial order. We checked ten original relaxations, 99 load states and 99 releases. One of the 100 pushes stopped at a displacement or coordinate guard before it produced a state. The [raw readings](../reports/load-paths.json.gz) include the two extra distributed loads per body. The common mass ceilings allow different actual masses. At 92% the free design used 413.997 Da more than its regular counterpart. Only the spring study above compares against that tighter allowance.

This result applies to ten preselected drawings at one torque, with the hub fixed and the teeth unchanged. The search used carbon springs. AIREBO supplied the independent static check. [Service Loads](service-loads.md) asks how often the same gears also work at other torques.
