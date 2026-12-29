# Where can a compliant gear lose weight?

What would a gear look like if you could keep only the carbon that helps it carry a load? Start with the same 16-tooth follower. Make two [design searches](../configs/load-paths.json) compete. One can change the size, location and number of regular openings. The other can remove and restore individual carbon sites at different depths. The challenge for both is to make a light gear whose response stays within the specified range as the load moves around it.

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
