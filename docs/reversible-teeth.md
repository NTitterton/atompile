# Can the same gear improve in both directions?

The [finer tooth search](angular-resolution.md#does-it-help-in-both-directions) reduced RMS torque error by 0.14% when the load was equally likely to turn in either direction. It actually made things worse at positive torque. Is that tradeoff necessary? A designer may only know that 40% to 60% of the load cases will be positive. A more demanding customer could require lower error even if **all** the loads point in either direction.

Use the same 115,570.736 Da pair, four allowed cuts on each of sixteen teeth, shaft locations, centering tolerance and ±925 pN nm loads. The reference repeats tooth 0, the best uniform pattern at equal shares. We already know the earlier winners and their performance at the midpoints. This follow-up uses a [separate grid](../configs/reversible-teeth.json) for verification.

## Choose a design for an uncertain mix

On the 4,096 original fine-grid positions, let $P$ and $N$ be the sums of squared input torque error in the positive and negative directions. Use the same readings for the reference, written $P_0,N_0$. For a positive share $w$, the ratio of mean squared errors is

$$
R(w)=\frac{wP+(1-w)N}{wP_0+(1-w)N_0}.
$$

The denominator is positive. The sign of the slope depends only on $PN_0-NP_0$. The largest value anywhere in an interval must therefore occur at one of its ends. Use exact integer fractions. Ties go to lower total squared error, then the smaller pattern code.

| Question | Positive share | Quantity to minimize |
| --- | ---: | --- |
| Equal shares | 50% | $R(0.5)$ |
| A modest imbalance, the main challenge | 40–60% | $\max(R(0.4),R(0.6))$ |
| Either direction alone | 0–100% | $\max(R(0),R(1))$ |

The original gear competes. Also nominate the best distinct challenger for each question among those that at least match its total. A win requires a strict reduction. Repeating the reference is a valid decision when no change helps.

## How to check every contender

All three intervals contain 50%. A gear with $P+N>P_0+N_0$ is already worse than the reference at that point. We can discard it without missing a winner. We counted 27,850 assignments with a strictly lower pooled sum before checking individual signs or centering.

The [enumerator](../src/atompile/reversible_teeth.py) divides the teeth into two arcs of eight. Positions touching the boundary of the arcs determine all interactions between the halves. For each combination of boundary teeth, sort the two lists of interior losses independently. For any choice on one side, the acceptable matches on the other side form a prefix of the sorted list. Recover the full codes, including exact ties. Recompute their losses separately by sign. Apply all 17,619 balance exclusions and check the [independent count](../src/atompile/tooth_counts.py) on another division of the ring.

Repeat with the cut between arcs shifted by five teeth. Both passes must yield the same sorted entries, decisions and atomic descriptions. Check the reference and equal-share winner against the previous search. The candidate file stores rows of `[integer code, positive squared ticks, negative squared ticks, eligible]`. One tick is 0.001 pN nm. In the result’s `signs` field a plus means lower error in that direction and a minus means higher. Read the positive torque result first. Ties have a separate count.

## Give the challengers new positions

Freeze the drawings before the contact runs. Evaluate each complete gear at $(4k+1)/1024$ input pitches for $k=0,\dots,4095$. This grid shares no angle with the 4,096 search positions or their 4,096 midpoints. At every position, test both signs using 1,401 lag samples and 32 bisections. Compare at the original 8.150 nm spacing first. Repeat at **8.145 and 8.155 nm** to see how much an error in the distance between the shafts matters. Keep the register and axial offset fixed.

The primary test is the distinct 40–60% nominee against the unmodified reference at the original spacing. Both gears must hold both loads throughout the turn. Require lower squared error at both ends of the interval. Also compare that nominee to the equal-share choice and report the other intervals and spacings. Keep failures separate from numerical errors. These are stationary rigid contact tests. A design that works in both directions still needs a test of the actual reversal in motion.

## Repeat the selection

Use the [research environment](../AGENTS.md#checks) and the published [contact library](../reports/angle-library.json). Use `--record` for the first pass with new output paths. Use `--verify` on a published selection.

```sh
python scripts/workshop/reversible_teeth.py --verify
```
