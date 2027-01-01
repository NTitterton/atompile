# Can a wheel under 122 kDa pass both a twist test and a driving test?

[Light Drive](../configs/light-drive.json) compares five ways of reshaping the inside of [Move 42](trim-exchange.md). Keep the teeth, outer dimensions, chemical composition, shaft positions and speed control fixed. Change which carbon atoms carry the load between the axle and the teeth.

Each pair weighs **121,998.151 Da**. That includes the eight-tooth driver, the sixteen-tooth follower and all their hydrogen caps. It excludes the motor, bearings, sensors and brake. A candidate removes a net 24 carbon atoms and eight hydrogen atoms from Move 42 for a saving of 296.328 Da, roughly 0.24%. Four existing examples have 6,589 carbon atoms, 3,506 hydrogen atoms and 11,425 carbon–carbon bonds in the follower. They differ in where those bonds run.

## Choose one drawing from each source

| Source | Which wheels enter | What can change |
| --- | --- | --- |
| [All Cuts](all-cuts.md) | All 83 balanced four-cut wheels | Remove four paths |
| [Restored Paths](restored-paths.md) | 12 nominated wheels | Remove five paths and put one back |
| [Paired Supports](paired-supports.md) | 16 wheels on the first four test layouts | Change which support fills a gap |
| [Two Bridges](two-bridges.md) | Every force nominee saving 24 carbon atoms | Remove six paths and restore two |
| [Evolving Paths](evolving-paths.md) | Every distinct force nominee | Move sites beyond the original menu |

The first panel includes four wheels with [previously published measurements](../reports/four-cuts.json). Those results, the starting geometry and the [mount search](common-drive.md) informed this design. We specified this comparison during the static experiments, before opening their new outcomes. Panel sizes differ and choices use measured outcomes. A win here is evidence for a particular drawing. We cannot use this test to infer which search method wins at an equal evaluation budget.

For each panel include **all** of its measured wheels at the target mass, even when the solver stopped. Recheck the eight signed tests at a nominal 1,070 pN nm. Each must resolve, bend from 20 through 40 millidegrees in the requested direction and return on unloading. The [ordering](../src/atompile/light_drive.py) uses the following tie breaks in order.

1. Most passing directions.
2. Most returns.
3. Most resolved angles.
4. For wheels with eight valid angles, largest minimum distance from either band edge across all directions. Angles outside the band give negative distances.
5. Lowest SHA-256 digest of the original removed site numbers, sorted and stored as little-endian 64-bit integers.

Publish that ordering and the selected atom list before launching the wheel. **If no wheel in a panel passes all eight directions, still run the first choice.** It can tell us which requirement limited performance. It cannot win.

## Drive the same pair from rest

[Rebuild](../src/nanollm/workshop/light_drive.py) each selected part from the original atom sites and check its identity. Require the same driver, exterior atom coordinates, chemical formula, number of bonds and swept dimensions. Check the cap count, center shift and site digest against the static drawing.

Use Move 42's [registered mounting](../reports/common-drive-mounts.json), 80.5 Å between the axes and −5.75 Å axial shift. Do not optimize a mount for the new wheels. For each of 16 starting positions, start from rest in both directions with the same brake rated at 1,070 pN nm at one output revolution per 672 ps. Update the 535 pN nm drive torque from the measured speeds every 2 ps through 82 ps. Restore full torque at 84 ps and leave it on. Follow three consecutive 672 ps intervals without a reset.

Both time steps, 5 and 1.25 fs, have to pass all three intervals under the existing [Common Drive](common-drive.md) checks. An unseated pair or an interrupted run earns no work. The two numerical grids have to start from the same equilibrium. Repeat all 64 trajectories in reverse order on the same host and compare their full records. The two grids and both traversals describe the same 32 signed starts per wheel.

**Does at least one drawing pass all eight static checks and all 32 signed starts?** Of those that do, rank by the smallest mean brake torque over all starts. Compute the time average for each three-interval run, use the lower of the two grid estimates, and maximize the worst value. Keep exact ties. If no drawing qualifies we report no winner.

Also compare work per moving mass with the parent and intact pairs on matching positions and directions. Include failed starts as zeros. Move 42 uses the same mount. The intact comparison uses its own original calibration, so it also changes spacing. The [runner](../scripts/workshop/light_drive.py) reports differences on common passes separately to show the effect of selecting successful runs.

## Limits

The AIREBO test relaxes a flexible structure under a prescribed load. The drive treats the two wheels as rigid bodies. It can distinguish differences in inertia, contact, seating or timing. It cannot reveal whether a particular path buckles mid-turn, accumulates fatigue or survives a thermal bath. A joint pass means the same drawing cleared two separate simulations. It gives no assurance of manufacturability.

## Reproduce

Use the [CPU environment](../AGENTS.md#checks) with the original geometry and native kernels. Recheck each force archive with the source study first. For the published comparison use the published SHA-256 digests. Rebuilding published reports with `select`, `record` or `combine` needs fresh output paths. The four historical controls only need to run once per root.

```sh
run=scripts/workshop/light_drive.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$run" control --workers 2
panel=cuts
python "$run" select --panel "$panel" --source "$STATIC"
python "$run" review --panel "$panel" --source "$STATIC" --choice "$CHOICE"
for step in inputs measure repeat record verify
do
    python "$run" "$step" --panel "$panel" --source "$STATIC" --choice "$CHOICE" --workers 2
done
python "$run" check --panel "$panel" --source "$STATIC" --choice "$CHOICE" --sha256 "$DRIVE"
```

Use the same procedure for `restored`, `paired`, `bridges` and `evolved`. To audit an existing report, run `review` and `check` only. The final command takes the Common Drive confirmation digest and the five Light Drive digests in that order. Replace `replay` with `combine` and omit `--sha256` when creating a new report.

```sh
python "$run" replay --baseline "$COMMON" --reports "$CUTS" "$RESTORED" "$PAIRED" "$BRIDGES" "$EVOLVED" --sha256 "$FINAL"
```

## Selected gears

Each row links to the ranked drawings and the selected gear’s carbon sites. A negative margin means that at least one signed twist exceeded the allowed band. The results for motion follow the selection.

| Source | Candidates | Selected gear | Static passes | Smallest margin in millidegrees |
| --- | ---: | --- | ---: | ---: |
| [Restored Paths](../reports/light-drive-restored-choice.json) | 12 | `restore-09-10-15-17-19-44` | 6/8 | −0.45347 |
