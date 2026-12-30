# How much material can we trim from the nine openings?

At 92% of the original mass limit, [one gear with nine uneven openings](load-paths.md#which-gear-was-lightest-after-the-load-test) passed every static test. At 90%, both of the lighter designs bent too far. Between the winning gear and that tighter limit lie just 2,375.858 Da. Can we bridge that gap by letting the openings grow **one short chain of carbon at a time**?

We start at 125,077.509 Da, including the S8 driver, the H16 follower and all hydrogen caps. We chose this gear after seeing its successful AIREBO measurements. These are follow-up experiments on public practice drawings.

## Which carbon comes off next?

At each step, list every chain of two to ten carbons that we could peel off an inner surface. Each carbon in a chain has exactly one neighbor left in the gear. The ends have one more neighbor within the chain and the middle sites have two. The cut saves the mass of those carbons and two hydrogens after capping. Rebuild the rotor and check the carbon skeleton, hydrogen positions, clearance and balance. Count every rejected move. The teeth, outer dimensions and mounting stay fixed.

For each surviving proposal, let the **whole** carbon spring network respond to the same four opposing pairs of forces. Both searches begin with the same gear and evaluate the same alternatives at their first step. They differ in which stiffness loss they tolerate for a given mass saving.

| Path | Score to preserve |
| --- | --- |
| Weakest | Minimum stiffness over the four axes |
| Mean | Average over all four axes |

Choose the smallest loss per unit mass removed. For the mean, summing the four stiffnesses gives the same ranking. Round each stiffness to eight places in Å² and compare fractions with integer arithmetic. Break ties by removing more mass, then by carbon index. There is no reward for opening count or regularity. A cut can change what is possible at the next step.

Record the first gear at or below 91%, 90%, 89% and 88% of the solid pair’s 136,335.168 Da. End a path at the last limit, after 96 cuts or when no eligible candidate remains. Keep any empty slots. Reevaluate each selected drawing with the same forces and with the forces shifted by one tooth. Only the original four axes guide the search. Repeat the decisions with the candidates presented in reverse order.

## Did the free search need its extra mass?

The original free designs always used more of their allowance than the regular ones. In a separate comparison, give the free search exactly the mass each regular winner used. We already know the [four spring selections and the missing fifth](load-paths.md#which-shapes-reached-the-atomistic-test). At 94% the free design is 5.538 Da lighter. At 92% it is 230.735 Da lighter. We can now test whether each passes the same atomic load and recovery checks as its regular counterpart.

## What counts as a pass?

For both studies, repeat the [opposing-sector test](opposed-loads.md) at 1,000 pN nm using AIREBO. With the hub fixed, require 20–40 millidegrees of response and a successful return after every one of eight signed pushes. Keep the two whole-rim checks separate. The main outcome is the lightest **trimmed** body that passes, compared with the starting mass. The mass-matched drawings form their own comparison. A successful static check says nothing yet about service life or sustained power transmission.

The [protocol](../configs/edge-trimming.json) records the preliminary checks. Each of the 24 candidate chains on the nine-opening gear was individually removable. Two random walks reached 87.20% and 87.58% after 80 removals. Those checks concerned geometry and mass alone. They gave no stiffness or recovery results for the proposed children.

## Follow a chain

The [search](../src/nanollm/workshop/edge_trimming.py) represents a chain by the sorted site numbers in the original solid follower. A step includes all attempted moves, even those rejected when rebuilding the carbon body. The zero-based `pick` indexes that sorted list. The cumulative set of deleted atoms recovers each intermediate gear. The [replay code](../src/atompile/edge_trimming.py) checks each fraction, the order of the inventory, stopping rule and first crossing of each mass limit.

Keep the [Load Paths histories](../reports/load-paths-search.json.gz) beside the earlier nominations and results. With the [simulation environment](../AGENTS.md#checks), choose a new directory `SEARCH` with an existing parent. Use `pack --record` in place of `pack --verify` only with fresh report destinations.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
script=scripts/workshop/edge_trimming.py
for path in weakest mean
do
    python "$script" search --path "$path" --root "$SEARCH" --workers 2
    python "$script" repeat --path "$path" --root "$SEARCH" --workers 2
done
python "$script" pack --root "$SEARCH" --verify
python "$script" check
```

The final command uses the stored histories. It re-enumerates every removable chain, reconstructs each selected drawing, checks the stiffnesses with another implementation and calculates the shifted responses. It does not rerun the spring solve for every rejected proposal.

## Measure a nominated gear

After locking the plan, use its SHA-256 for `PLAN`, the serial [LAMMPS build](bevel-flex.md#reproduce-the-comparison) for `LIBRARY` and a fresh work directory for `STATES`. Reconstruct each gear from the initial lattice. Compare both orderings of the signed loads and require identical recorded positions and forces.

```sh
script=scripts/workshop/edge_trials.py
for phase in measure repeat
do
    python "$script" "$phase" --library "$LIBRARY" --workers 2 --plan "$PLAN" --root "$STATES"
done
python "$script" pack --verify --root "$STATES" --plan "$PLAN"
python "$script" check --plan "$PLAN"
```

For a new experiment, use `pack --record` once before verifying. The final command uses the released readings. The [grader](../src/atompile/edge_results.py) separates the two new paths from the four mass-matched selections. A success in the matched comparison cannot stand in for a missing trimmed winner.

## Which drawings will face the atomistic test?

Both paths reached all four limits, with identical decisions in reverse candidate order. Of 2,604 proposed cuts across both [histories](../reports/edge-trimming-search.json.gz), 728 would unbalance the gear. The other 1,876 received a spring calculation. A chain that remains available can appear at multiple steps.

| Limit | Path | Cuts | Pair mass, Da | Weakest axis, Å² | Weakest shifted axis, Å² |
| ---: | --- | ---: | ---: | ---: | ---: |
| 91% | Weakest | 16 | 124,000.296 | 255.34 | 245.96 |
| 91% | Mean | 16 | 123,976.274 | 254.45 | 245.23 |
| 90% | Weakest | 31 | 122,612.813 | 235.30 | 226.64 |
| 90% | Mean | 30 | 122,698.906 | 237.06 | 230.21 |
| 89% | Weakest | 48 | 121,317.386 | 194.19 | 189.12 |
| 89% | Mean | 48 | 121,317.386 | 194.01 | 192.34 |
| 88% | Weakest | 68 | 119,967.867 | 148.65 | 150.69 |
| 88% | Mean | 71 | 119,925.786 | 150.98 | 151.34 |

At the 90% limit the earlier regular and uneven drawings scored 174.13 and 150.45 Å² on their weakest axes. The two new entries score above 235 Å², though both use a little more mass. At 89% the two drawings have identical mass and nearly identical minimum stiffness. Rotating the load reveals a larger separation. The [frozen roster](../reports/edge-trimming-plan.json) contains these eight drawings plus four earlier selections for the matched comparison. None of these spring estimates establishes a pass.

## Did growing the openings work?

**Yes at the 90% mass limit.** Protecting the weakest direction produced a moving pair of **122,612.813 Da** after 31 chain removals. That saves 2,464.696 Da (1.97%) from the nine-opening start and 10.07% from the **solid interior with the same profile 963 teeth**. The driver stayed the same. This was the lightest of the three successful trims among eight filed candidates. [Measurements](../reports/edge-trimming.json) and [per-direction records](../reports/edge-trimming.json.gz) agreed on a second traversal with the order reversed on the Spark.

| Limit | Goal | Pushes in band with return | Returns | Smallest–largest response, mdeg |
| ---: | --- | ---: | ---: | ---: |
| 91% | Weakest | 8/8 | 8/8 | 31.738–34.832 |
| 91% | Mean | 8/8 | 8/8 | 31.692–34.948 |
| 90% | Weakest | 8/8 | 8/8 | 33.139–36.531 |
| 90% | Mean | 4/8 | 4/8 | 33.007–50.464 |
| 89% | Weakest | 6/8 | 8/8 | 37.900–40.766 |
| 89% | Mean | 6/8 | 8/8 | 37.777–40.089 |
| 88% | Weakest | 0/8 | 8/8 | 44.456–45.018 |
| 88% | Mean | 0/8 | 8/8 | 44.494–46.452 |

The two 90% candidates differ by just 86.093 Da. The mean policy produced the **higher** minimum spring stiffness on the four original and four shifted axes. It still lost four releases in the flexible calculation. All four positive pushes left an atom displaced about 0.162 Å. All four negative pushes passed. The weakest-direction candidate returned within 0.000001 Å each time. The same sign dependence appeared on the distributed diagnostic load. These observations do not identify a physical cause.

Both 89% trims returned but exceeded 40 millidegrees on sectors 2 and 6 in both directions. Even the closer candidate missed the ceiling by 0.089 millidegrees. The identical mass does not imply the same stiffness or the same largest twist.

## How fair is the mass comparison?

In the separate matched study the regular 92% drawing failed all eight pushes. The uneven drawing passed all eight while using 230.735 Da less. At 94% the regular drawing passed and the uneven one passed four. At 96% both passed. At 98% neither did. There was no admissible uneven match at 90%. The new 90% winner is **284.657 Da heavier** than the earlier regular 90% drawing, so we cannot claim an equal-mass victory there.

These checks start from an independent equilibrium at **1,000 pN nm** nominal torque. Higher loads, cumulative drift, and driving a brake still require their own tests. The earlier [smaller-rim result](balanced-rim.md) used different teeth and different fixtures.
