# Can the unloaded rim tell us whether the gear will return?

The [first release](prepared-gears.md#where-did-the-gear-settle) left 952 sites displaced on a gear with irregular openings. The [88 fresh repairs](return-exchange.md) all keep those exact sites in the drawing, including every hydrogen cap. Each trades material elsewhere inside the gear. If an edit helps the rim return, the original shift may have already happened during the initial relaxation.

To check, keep the original unloaded shape **A** and the shape after the missed return **B**. For every repair compare the local shape before loading and after release with both references. The [analysis plan](../configs/rim-patch.json) uses the earlier measured failure and the drawings. We set these comparisons while the new measurements were in progress. We had seen trial progress, including one short path in a separate sequence run. We had not inspected the new release coordinates or scores. Nothing here changes the nominated edits or the main score.

## Find the same patch across drawings

In each drawing identify an atom by its element and exact pre-relaxation coordinates. Array indices can change after a trade. There are 10,552 sites shared by all 89 drawings. The 29 that moved more than 0.10 Å after the original release are among them. They include 10 carbons and 19 hydrogens.

Measure the distances between all 406 pairs of these 29 sites. Translation and rotation of the patch leave these distances unchanged. Across the 406 distances, A and B differ by 0.071159 Å RMS. Call a state A-like or B-like if its RMS difference from that reference is at most a quarter of the A to B difference. Treat anything else as a separate category. Check tighter and looser radii of 10% and 40%. Record the continuous distances too.

A rigid shift can matter to the gear even when local distances stay unchanged. Also report the fraction of **all squared residual displacement** on each repair accounted for by the original 952 sites, as measured with the hub fixed. The official return criterion uses every atom and the change in energy.

## Predict one release

Before using a repair’s first high negative push on sectors 0 and 4, look at the relaxed zero. Predict a return if it is B-like, a missed return if it is A-like and abstain for other shapes. Count abstentions and unresolved cases against the score out of 88. Compare with always predicting return and always predicting a miss. A separate twist limit still applies in [the full trial](return-exchange.md).

Inspect the starting shape, held shape and return shape separately. An A-like start that ends B-like differs from a shape that was already B-like before loading. This comparison can distinguish those histories without identifying the mechanism. The 88 edits share a parent chosen for its missed return. They cannot establish predictive accuracy on a different gear.
