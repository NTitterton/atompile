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

## Reproduce the site map

Run the [builder](../scripts/workshop/rim_patch.py) from the repository root. Set `STATES` to the directory containing the [Service Loads states](service-loads.md#repeat-the-experiment) and later `return-exchange/screen`. The planning step reads only the earlier failure and the drawings. It requires the same root, atom labels and bonds as the [archive builder](gear-recovery.md).

```sh
job=scripts/workshop/rim_patch.py
python "$job" plan --root "$STATES" --check
```

To create the [map](../reports/rim-patch-plan.json) in a fresh build, omit `--check`. It retains the original indices of all 952 sites, each repair’s ordered 29-site map and the digest of its complete assignment. Two passes on the Spark agreed on all 89 mappings. Pass the plan and screening digests after both complete repair measurements become available.

```sh
plan=$(sha256sum reports/rim-patch-plan.json | cut -d' ' -f1)
screen=$(sha256sum reports/return-exchange-screen.json | cut -d' ' -f1)
set -- --plan "$plan" --screen "$screen"
python "$job" verify --root "$STATES" "$@"
python "$job" table --tables "$TABLES" --manifest "$MANIFEST" "$@"
```

Substitute `record` for `verify` for a new measurement report. The last step uses the combined Gear Recovery archive. It checks the identities, forces and grades again and must recover the same table. The abstention and unresolved counts can overlap when the starting coordinates are missing.

## What happened in the first cycle

We could identify the starting patch on 82 of 88 drawings. [The measurements](../reports/rim-patch.json) gave only two shapes at either end of the cycle. The counts stayed the same at all three distance thresholds.

| Unloaded before the push | Unloaded after release | Edits | Passed | Confirmed misses | Unresolved |
| --- | --- | ---: | ---: | ---: | ---: |
| B | B | 45 | 45 | 0 | 0 |
| A | B | 21 | 0 | 21 | 0 |
| A | A | 5 | 4 | 0 | 1 |
| A | Missing | 11 | 0 | 0 | 11 |
| Missing | Missing | 6 | 0 | 0 | 6 |

The starting patch predicted **66 of 88** returns or misses correctly. Always saying return scored 49. The six missing starts were abstentions, already counted in the 18 unresolved results. Those unresolved trials are concentrated on one side of the comparison. Conditioning on a successful solve would hide this.

All 21 confirmed misses went from A to B. On these, 97.25% to 97.37% of the squared shift occurred at the same 952 sites implicated in the original failure. The largest shift was between 0.221 and 0.223 Å. Energy fell by 0.0403 to 0.0404 eV. This is consistent with different edits allowing the same patch to settle at different times.

The exceptions matter. **16, 19, 20 and 87** began near A and successfully returned there. Option 28 also ended near A but did not meet the numerical requirements. All six successful [shortlist](return-exchange.md#shortlist-frozen-before-the-other-cycles) entries already started near B. Entry 63 started near A and its loaded state is missing. The selection rule never used this patch information. We need to test the four exceptions separately to see whether their advantage survives a change in load.
