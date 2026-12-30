# Can a gear settle into a useful shape after the first push?

One [irregular gear](service-loads.md#the-missing-return) met every deflection limit and returned to its starting coordinates on 23 out of 24 trials. The remaining trial ended 0.040299 eV lower in energy. What happens if we deliberately give it that one load before we start measuring service?

## The initial change

Use a nominal **−1,265 pN nm** on opposing sectors 0 and 4. Remove the forces and relax. The largest residual on the 96% free design was 0.22262 Å on a hydrogen. A total of 952 atoms, including 553 carbons, moved by more than 0.01 Å. The other three designs below all had maximum residuals under 0.000001 Å for this same push.

Use the [stored release](rim-limits.md) of each gear as its new zero. Both original measurement passes must agree on its identity. Keep the finished atom order, all positions and forces, the support and the loading sites. Make no changes to the drawing. The [protocol](../configs/prepared-gears.json) identifies the four exact drawings and their released states. We chose this preparation after seeing the failure. The unprepared gear still fails the original challenge.

| Role | Drawing | Pair mass (Da) | Reason |
| --- | --- | ---: | --- |
| Primary | 96% free | 130,736.706 | All deflections passed, one missed return |
| Repeated | 96% regular | 130,548.392 | Same mass limit, different pattern |
| Light | 92% free | 125,077.509 | Lightest pass at both lower torques |
| Solid | [Shims, profile 963](five-loads.md#which-parts-count) | 136,335.168 | Passed all three torques |

## A deliberate preparation counts as one extra cycle

From this one prepared state, start each test independently at nominal torques of 875, 1,070 and 1,265 pN nm, in both senses at each of the four pairs of sectors. Keep every [Service Loads rule](service-loads.md#count-the-outcomes). Each push must bend the gear by 20–40 millidegrees. After release the maximum residual must be at most 0.01 Å and the energy must return within 0.00001 eV. The reference for these two limits is the prepared state.

**Does the primary gear pass 24 of 24?** That includes another −1,265 pN nm on sectors 0 and 4. Report every gained and lost case and the largest deflection at each level. Check whether the solid gear retains its complete pass. These are independent branches from one prepared state, so this test cannot establish endurance under successive loads.

## Reproduce the comparison

Start with both sets of the [Service Loads coordinate files](service-loads.md#repeat-the-experiment) in `STATES` and use a separate empty directory `PREPARED`. Keep the same serial simulator and potential. The [runner](../scripts/workshop/prepared_gears.py) reads the negative releases from both earlier passes and rechecks the energy and force on the starting structure. It requires a complete second sweep in reverse order. Every state and solver reading must agree.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
script=scripts/workshop/prepared_gears.py
set -- --starts "$STATES" --root "$PREPARED" --library "$LIBRARY" --workers 2
python "$script" origins "$@"
for level in low middle high
do
  python "$script" measure --level "$level" "$@"
  python "$script" repeat --level "$level" "$@"
done
python "$script" verify "$@"
python "$script" check
```

Use `record` in place of `verify` for a fresh output. Once the measurements are available, only `check` is needed to reproduce the [comparison](../src/atompile/prepared_gears.py) from the reports.

## What changed after preparation?

The 96% irregular gear passed **24 of 24** from its prepared reference. The 96% regular gear passed 18 and the solid reference passed 24. They received the same extra pulse. These four preparations and 96 signed cycles were each repeated on the Spark. The [full record](../reports/prepared-gears.json.gz) matched in both directions of traversal.

| Design | Original passes | Prepared passes | At 875 | At 1,070 | At 1,265 | Largest twist after preparation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96% free | 23 | **24** | 8 | 8 | 8 | 39.768 mdeg |
| 96% regular | 18 | 18 | 8 | 8 | 2 | 42.855 mdeg |
| 92% free | 18 | 18 | 8 | 8 | 2 | 43.416 mdeg |
| Solid reference | 24 | 24 | 8 | 8 | 8 | 38.302 mdeg |

Only one decision changed. On the −1,265 pN nm pulse that shifted it earlier, the primary gear twisted by 36.281 millidegrees after preparation, down from 38.635. Its largest atomic displacement after this release was 3.33 × 10⁻⁸ Å from the **new** reference. The initial shift from the old reference still counts in the original score.

The primary design’s largest twists at the three torques were 27.494, 33.631 and 39.768 millidegrees. Across all 24 trials its largest residual was 6.14 × 10⁻⁷ Å, and the largest absolute energy change after release was 4.02 × 10⁻⁹ eV. All four gears returned within tolerance after all their prepared trials. Excess twist accounts for all remaining failures.

The passing irregular pair weighs **4.11% less than the solid reference**. Both use the same trimmed teeth. The original untrimmed pair exceeds the size limit. It is 0.14% heavier than the regular pair under the same budget. Its tightest margin is just 0.232 millidegrees below the upper limit. That small margin and our retrospective choice of pulse matter when interpreting the [comparison](../reports/prepared-gears.json). Test the [whole sequence without resets](load-sequences.md) before drawing conclusions about repeated use.

## Where did the gear settle?

[![The left rim stays displaced after the first release. After the next push every site returns to that new position.](../examples/assembly/settling.png)](../examples/assembly/settling.html)

[Switch between the original and prepared coordinates](../examples/assembly/settling.html) in a local copy. Both releases have **952 atoms beyond 0.01 Å from the original position**. Measured from the first release, the second has zero. The first release and the start of the second push have identical positions and forces.

Of those 952 sites, 537 were in sector 3 and 351 in sector 4. Both sectors are on the left. Together they account for 98.00% of the sum of squared displacements. A separate breakdown by direction puts 78.95% of the same sum along the shaft. The two breakdowns overlap. The largest carbon shift was 0.12057 Å at site 2744.

Select **Two hydrogens** to see sites 6200 and 6155, the two atoms that moved furthest after the first release. Each caps a different carbon. Their separation increased from 1.93850 to 1.99059 Å. The two under-load distances agree to within a billionth of an ångström. Their locations help identify one part of the structure that shifted. This comparison alone cannot establish why it moved.

Rebuild the [viewer](../scripts/workshop/settling.py) from the measured states. Set `ROOT` to the common parent of `service-loads` and `prepared-gears`. The second command uses the [Gear Recovery tables](gear-recovery.md) once both studies have finished and the edition has been built. The builder checks the two signed load cycles, ordered arrays and their links to both reports. Remove `--verify` and add `--out comparison.html` to write a new copy.

```sh
python scripts/workshop/settling.py --states "$ROOT" --verify
python scripts/workshop/settling.py --tables "$TABLES" --manifest "$MANIFEST" --verify
```
