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
| [Paired Supports](../reports/light-drive-paired-choice.json) | 16 | `restore-00-03-04-10-15-41` | 4/8 | −1.16608 |
| [Two Bridges](../reports/light-drive-bridges-choice.json) | 5 | `b24-1395407` | 5/8 | Unresolved |
| [Evolving Paths](../reports/light-drive-evolved-choice.json) | 10 | `grown-032` | 6/8 | −0.45207 |
| [All Cuts](../reports/light-drive-cuts-choice.json) | 83 | `four-09-10-15-19` | 6/8 | −0.30639 |

## Which starts lasted three intervals?

A successful start must pass at both integration steps. The first column of motion results uses just the opening 672 ps interval. The next one requires all three. A disagreement counts one position and direction where only one grid passed all three. For specific work, average the conservative brake work per interval over all 32 starts, giving zero to failures. Divide by moving mass.

| Panel | Static | First interval | Three intervals | Grid disagreements | eV per kDa | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Restored Paths](../reports/light-drive-restored.json) | 6/8 | 32/32 | 32/32 | 0 | 0.312839 | No |
| [Paired Supports](../reports/light-drive-paired.json) | 4/8 | 32/32 | 32/32 | 0 | 0.312920 | No |
| [Two Bridges](../reports/light-drive-bridges.json) | 5/8 | 32/32 | 32/32 | 0 | 0.312922 | No |
| [Evolving Paths](../reports/light-drive-evolved.json) | 6/8 | 32/32 | 31/32 | 0 | 0.303214 | No |
| [All Cuts](../reports/light-drive-cuts.json) | 6/8 | 32/32 | 32/32 | 0 | 0.312825 | No |

**One launch only failed after 1,344 ps.** Look at [grown-032](../reports/light-drive-evolved.json.gz), opening 1, forward. Its follower averaged 92.82% of target speed over the third interval. Over the last half of that interval it managed 89.9185% at 5 fs and 89.9190% at 1.25 fs. Both fall just below the 90% minimum. Neither the average over that interval nor the first two intervals would have caught this. The full trajectory earns zero work under the scoring rule.

## Did any wheel meet both requirements?

**None of the five.** All 126 entries failed at least one signed static test. Four of the five selected wheels drove through every opening and direction despite the static misses. The [combined report](../reports/light-drive.json) therefore has no qualified torque floor and no winner. The [panel index](../reports/light-drive-panels.json) fixes every choice and trajectory along with the two full-mass controls.

Here is the comparison with Move 42, which passed all 32 launches and averaged 38.209 eV of brake work per interval, or 0.312431 eV per kDa. Each row shares its shaft placement and speed control. The minimum torque covers **successful starts only**. The first two numeric columns include every failure at zero credit.

| Nominee | Work per interval in eV | Change in work per kDa | Lowest passing torque in pN nm |
| --- | ---: | ---: | ---: |
| All Cuts | 38.164 | +0.126% | 965.39 |
| Restored Paths | 38.166 | +0.131% | 965.15 |
| Paired Supports | 38.176 | +0.156% | 966.93 |
| Two Bridges | 38.176 | +0.157% | 966.33 |
| Evolving Paths | 36.992 | −2.950% | 967.88 |
| Move 42 | 38.209 | 0% | 973.19 |

The four wheels that kept all 32 starts delivered slightly less brake work than Move 42, yet saved enough mass to improve work per kDa. One missed start outweighed that small advantage for `grown-032`. The follow-up [Split Paths](split-paths.md#which-wheel-bent-and-recovered-in-every-direction) changes the composition and uses a separate drive comparison.

## Rebuild all 126 gears

**Light Machines** combines the equal-mass static comparisons with the drives. The [reader](../src/atompile/light_machines.py) can reproduce each carbon selection and its hydrogen caps from three stored parts. The [replay](../src/atompile/light_replay.py) recalculates load classifications, joins each 5 fs trial to its 1.25 fs partner and recovers the final comparison with both controls.

Download [Light Machines on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/light-machines) with `python scripts/download_experiments.py light-machines`. The manifest SHA-256 is [`f61b9bedf8ba002f38a09d540589648a846b3974e548b8656873dd31c62cbbd3`](https://huggingface.co/datasets/nicktitterton/atompile/blob/315d21a357964f85e4cc2b50e2ce0ff6b193ad04/manifest.json). To rebuild, first complete all five panels and both Common Drive comparisons.

| Table | Rows | What a row means |
| --- | ---: | --- |
| `rotors/geometry` | 3 | Local coordinates and bonds of the S8 driver, intact H16 and H16 with tooth mask 963 |
| `candidates/geometry` | 126 | One entry in a mass-qualified cohort. `removed` lists original carbon indices on mask 963 |
| `loads/static` | 1,008 | One signed twist and release verdict. The original force summaries are in `plans/settings` |
| `finalists/geometry` | 7 | One selected assembly, including mass, diameter and installation |
| `starts/confirmation` | 448 | One requested launch on one integration grid |
| `trials/confirmation` and `signals/confirmation` | 448 each | A trajectory and its controller observations with the same ID |
| `intervals/confirmation` | 1,344 | One scheduled interval. Look at `measured` before using a number |
| `matched/confirmation` | 224 | A paired launch. Only a pass at both time steps earns credit |

Use a project checkout with PyArrow and NumPy. To produce the package from the completed studies, run the following in order. The build writes the digest to standard output. Use it as `LIGHT` before auditing the output.

```sh
export PYTHONPATH=src
python scripts/workshop/pack_light_drives.py build
python scripts/workshop/pack_light_drives.py audit --sha256 "$LIGHT"
python scripts/workshop/pack_light_drives.py audit --verify --sha256 "$LIGHT"
```

To read the tables, supply the trusted manifest digest in the `LIGHT` environment variable. After the edition joins the public registry, the reader can also look up that digest automatically. Inspect a single carbon drawing and the release of a driven wheel.

```python
import os
from atompile import light_machines as study, light_replay

db = study.evidence(sha256=os.environ.get("LIGHT"))
library = study.library(db)
row = next(study.rows(db, "candidates", "geometry"))
driver, gear = library.pair(row["drawing"])
print(row["panel"], row["rank"], gear.xyz.shape, gear.signature())
start, trial, signal, intervals = next(study.shaft.records(db, "confirmation"))
pose = library.release(start, trial)
if pose is not None:
    print(start["drawing"], pose.initial.shape, trial["credit_eV"])
print(light_replay.replay(db))
```

A fresh integration also needs the [contact kernels](../AGENTS.md#checks). Use `light_archive.simulate(library, start)` from `nanollm.workshop` to compute the release and drive, then compare with `study.shaft.recover(trial, signal)` on the original numerical stack. Keep both integration grids, both directions and all three intervals together when splitting examples. The two references reuse the chosen arms of [Common Drive](common-drive.md). The comparison adds 160 paired starts on the five nominees.

To try a selection rule, hide ranks, selection flags, verdicts, names, row order and release records. Sort by a stable hash of the physical drawing before revealing the geometry. Keep shared bodies together across panels. The 121 other candidates have no Light Drive trajectory. A different selection would need more simulation.
