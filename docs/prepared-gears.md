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
| Solid | Intact | 136,335.168 | Passed all three torques |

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
