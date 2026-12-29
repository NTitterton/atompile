# How many parts of a gear should share a load?

A gear bent by [39.61–39.69 millidegrees](reinforce.md#how-much-material-did-the-lightest-pass-need) with its outer rim held together. When we freed the rim and [pushed on just one eighth](rim-arcs.md#what-changed-when-we-released-the-rim) at a time, it moved by **118–165 millidegrees**. The brief asks for 20–40. Is it enough to distribute the force more widely, while leaving every atom of the outer rim free?

Keep the three earlier drawings. Hold the same hub carbons. Give each drawing the same **nominal torque of 1,000 pN nm** in each direction. Now vary how we apply the force. The [main test](../configs/shared-load.json) is equal sharing over all eight sectors of the reinforced follower. We will also measure the parent before reinforcement and the earlier, slightly heavier design.

## Read the whole rim after pushing on one part

Earlier we recorded every atom at both signs of 500 and 1,000 pN nm. The first score used each sector's own response. We can also read the movement of the other seven sectors during the same push. For each pair of sectors, multiply the measured displacement of each carbon on the receiving sector by its unit load vector and add those dot products. This measures the displacement along a hypothetical push on that sector. A tangential translation can contribute to it even if the rim hardly turns. We will fit an overall translation and rotation and report what remains.

One column of eight numbers describes a push at one place. Subtract the negative result from the positive at 500 pN nm. This gives the response over a range of 1,000 pN nm. Repeating for the eight places gives an eight-by-eight matrix $C$. If responses add linearly, the predicted motions at all sectors are $Cw$, where $w$ lists the eight fractions of the total torque. The displacement in the work done by the combined forces is the weighted average $w^T Cw$. For example, an equal split between sectors 0 and 4 uses their average movement, including any effect each push has on the other side.

We know from the original test that doubling a load changed single-sector stiffness by less than 0.15%. That observation concerns the diagonal of the matrix. We will check the rest, including the extent to which interchanging the force and the reading changes each response. Only the smaller loads will be used to select the allocation.

## Apply simultaneous forces

| Layout | Distribution of nominal torque |
| --- | --- |
| Opposite | Half to sector 0, half to sector 4 |
| Cross | A quarter to sectors 0, 2, 4 and 6 |
| Uniform | An eighth to every sector |
| Four | Choose up to four sectors and their shares, requiring zero net force |
| Eight | Choose up to eight sectors and their shares, requiring zero net force |

To select shares for the last two layouts, try every subset of sectors. Take the most resistant distribution predicted by the smaller loads, requiring nonnegative shares and canceling the net force in the plane. Two equal pushes on opposite sides need not cancel exactly on this atomic drawing. Breaking symmetry earns no extra credit. We will also report how far resistance could increase without the force constraint, within the same linear approximation.

Freeze these allocations and their predicted motions before applying the new loads. Relax each system again under the simultaneous forces. Report actual torque and local motion across **all** sectors, including the ones with no applied force. Neither sign may miss the deflection band or the original numerical and contact checks. On removing each load, every site must return to within 0.01 Å and the energy to within 0.00001 eV of the unloaded reference.

This experiment lets the investigator choose how to spread a load. A real mechanism would need contacts that deliver it. A design that takes several opposing pushes might need extra gears, additional input energy or more room. Those costs belong in an eventual machine comparison.
