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
