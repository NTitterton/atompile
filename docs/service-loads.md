# What is the lightest gear that works at three torques?

A compliant gear can be **too stiff at one load and too soft at another**. Test a single body at three operating points. For each torque, try all four opposing pairs of contact sectors and both senses. Can we keep every deflection between 20 and 40 millidegrees and still remove a large amount of carbon?

This is a public practice task for a flexible rim. The score counts static torque and elastic recovery. Only the follower undergoes the force calculation. The mass includes both the S8 driver and the H16 follower, including all attached hydrogen. The shaft, tooth shape and outer dimensions stay fixed. The [rules](../configs/service-loads.json) use the ten drawings already selected for [Load Paths](load-paths.md). Each design comes from repeated circular openings or free removal and replacement of carbon sites. Compare both methods at the same settings.

All twelve use [tooth profile 963](five-loads.md#which-parts-count). **Solid** means the body has no extra openings. The 136,335.168 Da reference already has trimmed teeth. The original pair with no cuts weighs 141,525.280 Da and exceeds this size limit.

## Set the loads on two familiar gears

Use only the solid reference and the earlier repeated openings called `spring-ring` from [Opposed Loads](opposed-loads.md). Freeze the rule before reading their results. For each familiar gear take its largest deflection $p$ over the eight signed pushes at 1,000 pN nm. Ignore the spread diagnostic. Assume linear response long enough to **choose** the operating points.

$$
T(p) = 5 \left\lfloor \frac{1000 \times 38.4}{5 p} \right\rfloor \quad \mathrm{pN\,nm}.
$$

The target is 4% below the upper bound. Round down to a multiple of 5 pN nm. The repeated openings set the low torque and the solid interior sets the high torque. Average the two, then round down to the same grid for the middle setting. The two controls also undergo all the new tests but cannot win the mass comparison.

## Predict before measuring

For each opposing pair, read the carbon-network stiffness $k$ of each familiar gear and of each new nominee. Fit a straight line between the two measured angles at 1,000 pN nm as a function of **compliance**, $1/k$. Do this separately for each sign. Estimate the angle on a new drawing by reading the line at its compliance and scaling by torque. Mark predictions outside the calibration range. For these forecasts assume intact recovery. The [program](../scripts/workshop/service_loads.py) commits the settings and estimates before the first service load.

The choice of controls makes this a transfer test from two familiar shapes to previously nominated ones. The 1,000 pN nm measurements on the new nominees belong to a separate experiment. They have no influence on the torque grid or the prediction.

### Frozen operating points

The [control measurements](../reports/opposed-loads.json) gave peaks of 43.6712682 and 30.2679799 millidegrees. The formula above gives **875, 1,070 and 1,265 pN nm**. The upper two loads require extrapolation in torque for every drawing. The [forecast file](../reports/service-loads-plan.json) retains separate flags for extrapolation in compliance.

The first attempt to generate the plan stopped before writing it. I had carried over a requirement that every service torque be below 1,000 pN nm. That ceiling conflicted with the published formula. The correction keeps the original rules, both calibration bodies and all ten nominees. The service fixture accepts only its planned magnitude in either sign and zero for release. Other experiments retain their original limits. The correction and forecasts precede all service measurements.

Of the ten nominees, the calculation predicts eight complete passes at 875, seven at 1,070 and three at 1,265. It predicts that all three high-load passes will also work at both lower settings. The lightest predicted across all three is the free design from the 96% budget at 130,736.706 Da. The lightest predicted repeated pattern is the 98% entry at 132,154.344 Da. Both designs from the 90% budget lie beyond the measured compliance range in all eight directions. These estimates assume perfect recovery.

## Count the outcomes

At each torque and for each body start from a new unloaded relaxation. Apply every signed push separately from this zero. The equal shares on opposite sides exert the same nominal torque. Their linear forces need not cancel. Use the displacement along the force, with a positive reading in the direction of loading. Require **both** of the following.

1. A resolved, intact push giving between 20 and 40 millidegrees inclusive. Compare the unrounded reading with the limits.
2. A resolved, intact release with every atom within 0.01 Å and total energy within 0.00001 eV of the same unloaded state.

A failure or unresolved case disqualifies that drawing at the setting. Keep every other trial. Check every coordinate and internal force in the reverse traversal. Also require identical zero states when returning to the same drawing at the other torques.

- **Lightest at all three.** For each method minimize pair mass among complete passes. The same shape must pass all 24 pushes and returns. Also report the lightest at each setting separately.
- **Most torque under a mass limit.** At 98%, 96%, 94%, 92% and 90% of the initial pair mass, consider all nominated bodies that fit. Find the highest tested setting that passes all eight directions. Then require the same gear to clear every lower tested setting too. List all passing settings and preserve ties.
- **How useful was the prediction?** Count false passes and false failures on new designs. Test whether the lightest predicted pass was feasible and how often the prediction selected the actual lightest design. Keep the controls separate.

The [scorer](../src/atompile/service_loads.py) allows a higher setting to pass even when a lower setting fails. These are three measurements of performance at specified torques. They leave behavior between samples open. A pass also leaves motion under load and physical strength untested.

[Try a mass budget on a CPU](rim-limits.md#find-the-lightest-working-shape) with the table reader. It keeps the control drawings out of the competition and preserves empty results.

## Repeat the experiment

Use the [same serial build](opposed-loads.md#reproduce-the-test) and the [original drawing histories](load-paths.md#repeat-the-searches). Keep the Opposed Loads measurements and the Load Paths nominations at their recorded digests. Use a fresh `STATES` directory. Each load level has its own folder. Use `--record` before verification when creating a plan or result in a checkout without those outputs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
script=scripts/workshop/service_loads.py
calibration=$(shasum -a 256 reports/opposed-loads.json | cut -d' ' -f1)
python "$script" plan --calibration "$calibration" --verify
plan=$(shasum -a 256 reports/service-loads-plan.json | cut -d' ' -f1)
set -- --plan "$plan" --root "$STATES" --library "$LIBRARY" --workers 2
for level in low middle high
do
  python "$script" measure "$@" --level "$level"
  python "$script" repeat "$@" --level "$level"
done
python "$script" pack "$@" --verify
python "$script" check --plan "$plan"
```

Only the last command is needed to check the grades from the reports.

## Which design worked across loads?

Only the solid control worked at all three loads. **The mass winner changed with the load.** The design cut from six evenly spaced circles at the 92% budget won at 875 pN nm. The nine uneven openings from the same budget could handle 1,070 at just 413.997 Da more. At that setting they beat the lightest passing repeated design by 2,696.087 Da (2.11%). That same free design was also lightest at 1,000 in the [separate Load Paths test](load-paths.md).

Each cell counts successful push and return cycles out of eight. A single missed direction disqualifies the drawing at that setting. Here the percentages are the mass limits used to nominate each gear, and the three torques are nominal loads in pN nm.

| Pattern | Budget | Actual pair mass (Da) | 875 | 1,070 | 1,265 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeated | 90% | 122,328.156 | 0 | 0 | 0 |
| Free | 90% | 122,592.568 | 2 | 0 | 0 |
| Repeated | 92% | 124,663.512 | **8** | 0 | 0 |
| Free | 92% | 125,077.509 | **8** | **8** | 2 |
| Repeated | 94% | 127,773.596 | **8** | **8** | 0 |
| Free | 94% | 128,132.420 | 4 | 4 | 3 |
| Repeated | 96% | 130,548.392 | **8** | **8** | 2 |
| Free | 96% | 130,736.706 | **8** | **8** | 7 |
| Repeated | 98% | 132,154.344 | 7 | 6 | 5 |
| Free | 98% | 133,564.574 | 0 | 0 | 0 |
| Control with openings | — | 122,643.563 | **8** | 0 | 0 |
| Solid control | — | 136,335.168 | **8** | **8** | **8** |

### The missing return

The 96% free gear came closest with **23 of 24**. At 1,265 its eight deflections ranged from 36.36704 to 39.83021 millidegrees. All met the limit. On the negative push at sectors 0 and 4, the unloaded structure settled 0.040299 eV below the initial energy and one atom ended up 0.22262 Å from its initial position. Even though the solver converged and detected no broken bonds, the return failed. Counting deflection alone would have declared this design the winner.

The lighter 92% free gear returned successfully on all 24 cycles. Six of the eight deflections at 1,265 exceeded the upper limit. On the 98% free design even the unloaded relaxation remained unresolved. Its trials count as failures, with no measured angles.

### Did the two calibration gears suffice?

The forecasts predicted 18 complete passes in 30 design and load combinations. Nine passed. There were nine false passes and no false failures. Mean absolute angle error rose from 0.00514 millidegrees on the two controls to 1.53402 on 211 valid pushes across the ten nominees. Of 240 requested pushes, 198 gave a valid return and 114 passed the full test. The estimate assumed that every drawing would recover. That assumption alone hid the failure of the leading high-load candidate.

The [scores](../reports/service-loads.json) and [measurements](../reports/service-loads.json.gz) include both controls and the unresolved cases. Both traversals on the Spark agreed. Compare only within these preselected shapes and settings. This static calculation leaves the response to repeated service, rotation and intermediate loads open.

[Can the lightest compliant gear drive the load?](service-motion.md) puts the same drawings under a viscous brake at the middle setting.

[After the first load](prepared-gears.md) asks whether that single missed return leads to a stable operating shape. The prepared test leaves these results intact.
