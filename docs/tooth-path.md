# How much worse must a gear get on the way to a better design?

Two gears tie for first place on the [directional torque grid](reversible-teeth.md#what-if-we-know-the-exact-mix). Just three neighboring teeth differ. Suppose you can edit one tooth at a time. Can you get from one to the other without ever accepting a worse drawing?

## Try it

The starting drawing is `0011110033111111`. The target is `0011110100111111`. Number the sixteen teeth from zero at the left. Each digit gives the choice of surface cut at one tooth. **You can edit any of the teeth**, revisit a design, use other cuts and take as many steps as you like. You cannot leave the set of geometrically allowed gears. We score a sequence of designs. No atoms move from one drawing to the next in a simulator.

Use the [reader installation](data.md#install-just-the-reader) in a checkout. Set `--edits` to 1, 2 or 3 to limit the number of teeth that can change in one move. Enter only the intermediate drawings, in visit order. The checker adds the starting drawing before your first move and the target after your last.

```sh
python scripts/tooth_path.py --edits 1 0011110030111111 0011110000111111
```

Minimize the **largest RMS torque error on any drawing visited**, including the start and finish. A lower peak always wins. The integer `worst` compares routes exactly. The field `rise` is the increase above the starting RMS in pN nm. Read the integer costs with arbitrary precision. A client using only double precision can lose the last digits.

This is a public practice problem. The scoring data, code and optimal solutions are all available. For a blind model evaluation, keep different gear families and conditions in reserve.

## What are we measuring?

For each sign at 925 pN nm, sum the squared input torque errors over 4,096 stationary positions. Each signed tick is 0.001 pN nm. Let $P$ and $N$ be those sums and let $w$ be the fraction of positive loads. The score of a drawing is

$$
\text{RMS} = 0.001 \sqrt{\frac{wP + (1-w)N}{4096}}.
$$

We deliberately chose the exact share at which the two drawings tie, $w = 1547169667729 / 2789970326107$, or about 55.455%. This is one of sixteen transitions between optima. It was the only one where more than one tooth changed. The checker weights the two signed sums by the numerator and the remaining part of the denominator before it takes the maximum.

All these drawings have the same body and moving mass. The search anchors each shaft and interpolates the response between samples of the output angle. This is a measure of how easy a design is to discover by editing. The height of the peak has no interpretation as physical activation energy.

## How low can the peak go?

Both endpoints score 172.770127 pN nm. Below, only digits 7, 8 and 9 are shown. The example solutions keep the other thirteen teeth fixed.

| Edits per move | Optimal route | Peak error, pN nm | Increase, pN nm |
| ---: | --- | ---: | ---: |
| 1 | `033 → 133 → 103 → 100` | 173.540016 | 0.769889 |
| 2 | `033 → 000 → 100` | 172.775975 | 0.005849 |
| 3 | `033 → 100` | 172.770127 | 0 |

Allowing two simultaneous changes cuts the least possible penalty by **99.24%**. No sequence of individual edits avoids that penalty on the search grid. A training procedure that insists on improving every intermediate drawing cannot cross from one optimum to the other.

## Could we detour through other teeth?

For every one of the 64 possible triples at teeth 7–9, optimize **all thirteen other teeth**, including the balance check. This gives a lower bound on the error of every gear having that triple. The [certificate](../reports/tooth-path.json) gives each bound and a full drawing attaining it. Reversing the order of elimination reproduced all 64 optima.

Draw an edge between two triples if they differ in at most the allowed number of digits. Every legal route through complete drawings gives a walk on this graph after dropping moves that leave the triple unchanged. The graph can make a route look too easy, because consecutive triple minima can rely on incompatible choices elsewhere. A path in this smaller graph can therefore give a lower bound.

For individual edits keep only triples with a minimum **strictly below** the score of `103`. Starting at `033`, the only other reachable triple is `133`. Reaching `100` must cost at least the score of `103`. The complete drawings in the first solution achieve that bound. With two edits the same check below the cost of `000` leaves only the start reachable. The second solution achieves that bound too. With three edits we can make a direct move.

The [solver](../src/atompile/tooth_path.py) searches both the graph of conditional minima and the eight actual combinations of the two endpoint cuts. It reports an exact answer only when the bounds coincide. To check it using the [research environment](../AGENTS.md#checks), run `python scripts/workshop/tooth_path.py verify`. For a score without loading the simulator use the [standalone command](../scripts/tooth_path.py) above.

## Will the same routes work at new angles?

Measure all eight endpoint combinations using complete gears at 4,096 new positions. The input advances by $(4i + 3)/1024$ pitches for $i=0,\ldots,4095$. The earlier search used numerators divisible by four. [Full-gear refinement](angular-resolution.md) used even ones, and the [spacing experiment](reversible-teeth.md#give-the-challengers-new-positions) uses those equal to one modulo four. Keep the ±925 pN nm loads, the original 8.150 nm shaft spacing and the axial offset and register fixed. Use 1,401 lag samples and refine the equilibrium by 32 bisections. Compare against another run in reverse order with smaller batches.

The endpoints may no longer tie, so measure the extra RMS error above the **worse** endpoint. The [primary test](../configs/path-transfer.json) asks whether individual edits still incur a positive increase and two edits reduce it. Compare both the previously chosen paths and the best new paths among these eight drawings. We cannot infer a new global bound on the other drawings from this sample.

For a second test, include the entire [set of optima](../reports/direction-changes.json) and [three reversible candidates](../reports/reversible-teeth-plan.json) in the trial. The union contains 25 distinct gears. At each whole percentage from 0 to 100, compare the original prediction against the best measured gear among all 25. Repeat for the two uniform candidates and compare the original recommendations with each other. Record ties, misses and the largest penalty from using a prediction. These 101 settings share the same contact data.

### Did the two-edit shortcut transfer?

**Yes, on the eight endpoint combinations.** The two endpoints separated slightly, at 172.770236 and 172.770308 pN nm. Relative to the higher error, moving one tooth at a time raised the peak by 0.769849 pN nm. Allowing two simultaneous changes cut that rise to **0.005862 pN nm**, a reduction of 99.24%. The earlier paths still attained the lowest peaks among these eight drawings. Three changes can move directly between the endpoints. The [record](../reports/path-transfer.json) includes `fraction_saved` on the squared cost scale. The percentage here uses the RMS increases.

All 204,800 equilibrium readings across the 25 complete gears resolved and [matched in reverse order](../reports/path-transfer.json.gz) on the Spark. Each of the 101 earlier predictions with freely chosen teeth still tied or beat every measured challenger at its assigned load mixture. The corresponding constrained prediction always matched the better of the two uniform candidates.

At positive shares from 0% through 59%, independent cuts beat the uniform choice. From 60% through 100% the two recommendations were identical. The largest reduction in RMS error was **1.21%**, from 175.387 to 173.266 pN nm, when every load was negative. Those 101 comparisons reuse numerical measurements from the same gears. They test selection within the fixed panel and say nothing about whether a different design would transmit useful torque in motion.

### Repeat the full-gear check

Set `FRESH` to a new work directory. Use the [compiled contact kernel](../AGENTS.md#checks) and the script below. Use `record` before `verify` only for fresh report destinations. The final `check` reads the released measurements.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pin=801d3bc1dd6aaa9c79a9caaecc3d314722e270e535afa94b8947f0ea150f6251
for phase in measure repeat verify check
do
    python scripts/workshop/path_transfer.py "$phase" --root "$FRESH" --workers 4 --plan "$pin"
done
```
