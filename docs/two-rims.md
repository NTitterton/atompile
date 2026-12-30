# Can the same light body work on two rim sizes?

In [Force Choices](force-choices.md#which-designs-passed-both-models), the six regular openings gave the only pass under both AIREBO and AIREBO-M. The lightest pass under AIREBO alone reached the angle guard under AIREBO-M even without a load. How much of that apparent advantage can a free cut keep if we require a pass in both models?

## Select the bodies

Start with **all twelve** passing interiors from the original [Compliance](compliance.md#which-designs-passed-both-cycles) and [Lighter Gears](lighter-gears.md#how-light-was-the-best-passing-pair) trials. All had tooth profile 963. Switch to profile 975, the lightest of nine profiles tied for [smallest swept diameter](small-rim.md). The S8 driver stays fixed. Look up the deleted carbon atoms in the intact H16, reconstruct the same internal openings on the new rim and replace missing bonds with hydrogen at the same sites. A valid transfer removes exactly 1,249.824 Da more from the pair.

The geometry pilot found 23 eligible drawings from 24 combinations. Only `975.240319-refresh-160` exceeded the existing 0.05 Å allowance on the transverse center shift from the body edit. It has no load measurement. Keep the successful original drawing. Report the [stricter balance checks](balanced-rim.md#three-distances-to-check) as a second ranking. They require the transverse center of mass of the completed drawing to lie within 0.05 Å of **both** its original position in the intact H16 and the shaft.

## Predict before measuring

A simple predictor assumes that changing the rim leaves the angular deflections of a given body the same. Multiply the original AIREBO values by **1.131335** for AIREBO-M. This factor is the median of the peak ratios for the four previously resolved larger drawings in Force Choices. Keep the full precision when deciding. Require all eight predicted deflections to be in the 20–40 millidegree band. This rule assumes convergence and successful recovery. It has no way of anticipating a numerical stop.

The regular ring and the body from proposal 296 already have AIREBO-M results. Omit both on both rims from forecast evaluation. Of the remaining 19 cases, this rule predicts 17 joint passes. Compare it with simply predicting success every time.

| Profile | Forecast for lightest new joint pass | Pair mass, Da | Saved from full reference |
| --- | --- | ---: | ---: |
| 963 | 240317-refresh-506 | 118,758.448 | 12.89% |
| 975 | 240317-refresh-506 | 117,508.624 | 13.81% |

Both forecast winners also satisfy the stricter balance rules. This is a prediction, made using the publicly known AIREBO response of each 963 body. The experiment can falsify it. The first objective is to find the actual lightest passing pair on each rim, including earlier controls.

## What counts as a pass?

Use the [original signed cycles and recovery limits](compliance.md#the-design-brief) with each model on all 23 drawings. Each model has its own unloaded equilibrium relative to the drawing. Resolve the checks in the same static fixture with the hub fixed, a rigid rim and the central region free. Report a measured band failure separately from a solver stop. Require both models to pass on the exact same drawing. Report the lightest for each rim under mass caps of 85%, 87.5% and 90% of 136,335.168 Da. Compare with the regular ring at that diameter.

The [protocol](../configs/two-rims.json) fixes 46 trials. Seventeen of these are known controls, including three in AIREBO-M. Require agreement on every saved quantity in all controls. Repeat all 46 trials in a separate process on the same host with reversed task order within each batch. Compare positions and forces exactly. Check residuals, contact counts, torque derivatives and energy independently in finished drawing order.

These are related force models of isolated static gears. Eligibility does not demonstrate motion or strength in contact. The twelve interiors were selected for good performance under one model. Success rates apply to that selection.

## Reproduce the comparison

The [lineup](../reports/two-rims-plan.json) lists the atom IDs on the 963 body, a digest of the corresponding intact-site indices, the two mass-center tests and every prediction. Exactly four drawings meet both stricter balance limits. These are proposal 506 from seed 240317 and proposal 279 from seed 240319 on both rims.

Use the [serial LAMMPS build](bevel-flex.md#reproduce-the-comparison) and the parameters from [Force Choices](force-choices.md#reproduce-the-comparison). Set `LIBRARY` to its shared library, `STATES` to an unused work directory and `NANOLLM_COMPARE` to the parameter directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
script=scripts/workshop/two_rims.py
python "$script" plan --verify
pin=f2a8a12070f05f5a82b8393048f5b10a84ebfda8c7bbbadce4ee26210e62fc3d
set -- --root "$STATES" --library "$LIBRARY" --parameters "$NANOLLM_COMPARE" --plan "$pin"
python "$script" measure "$@"
python "$script" repeat "$@"
python "$script" pack "$@" --verify
python scripts/workshop/replay_two_rims.py --plan "$pin"
```

Use `--record` for a fresh plan or result. During measurement and repetition, `--start` counts from zero and `--end` is exclusive. The final check only needs the published scalar reports. Packing requires every measured and repeated cycle.

The [replay command](../scripts/workshop/replay_two_rims.py) restores the original order of the two models before calling the frozen grader. The compressed file sorts its keys alphabetically. The original `check` command reads that order and rejects the formatted report even though the numerical values and every label match. The replay leaves the original measurements, plan, grader and report bytes intact.

## Which design passed both force models?

**Proposal 506 from seed 240317 won on both rims.** The [search that produced it](lighter-gears.md#which-designs-get-the-load-test) recalculated spring forces between cuts. The interior omits 1,456 carbon atoms. With the smaller rim the two gears weigh 117,508.624 Da. Their follower has a swept diameter of 104.155 Å and its center of mass lies 0.01394 Å from the shaft.

| Rim | Joint passes | Failures | Unresolved | Lightest pass, Da | Regular pair, Da | Saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 963 | 8 | 1 | 3 | 118,758.448 | 122,569.712 | 3.11% |
| 975 | 7 | 1 | 3 | 117,508.624 | 121,319.888 | 3.14% |

Both winners meet the 87.5% and 90% budgets. Neither rim had a passing pair at 85%. With stricter balance, both remaining interiors on each rim passed and 506 kept first place. The regular ring does not meet those extra balance limits. Its mass in the table provides a reference for the original comparison.

On 975 the new winner turned **30.364–30.369 millidegrees** in AIREBO and **34.415–34.419** in AIREBO-M. The largest residual angle after unloading was below 0.00049 millidegrees. Every atom came back within 0.000013 Å. These are deflections from the equilibrium for each model. The rim is rigid in this test, so a lighter tooth profile can reduce mass with very little effect on the measured response.

All eleven transferred bodies kept the same joint classification. Across the eleven comparable pairs in AIREBO and eight in AIREBO-M, peak response changed by at most 0.00119 millidegrees on transfer. Switching the force model changed the winner’s peak by about **4.05 millidegrees**. It pushed the still lighter proposal 296 beyond the upper limit on both rims. Three other interiors reached the rotation guard under AIREBO-M, leaving six combinations unresolved. Two are lighter than 506 on their respective rim.

The [advance predictions](../reports/two-rims-plan.json) picked both winners and classified 15 of the 19 prospective cases correctly against 13 for accepting everything. All four false positives were unresolved. In particular, treating all six unresolved cases as nonpasses accounts for the entire two-case advantage over accepting everything. These cases come from related pairs of drawings.

The [46 cycles](../reports/two-rims.json.gz) and [scores](../reports/two-rims.json) cover 414 states. Both passes reproduced positions, forces and the 17 previously known cycles. The [independent check](../reports/two-rims-audit.json) covers 4,062,474 atom records. Its largest difference between a torque and an energy derivative was 0.081 pN nm or less.
