# Would the edit still win after a different relaxation?

[Two unloaded states](sector-flex.md#can-the-same-gear-settle-into-two-states) of the same reference gear differed by over 2% in their response to a force on one arc. An edit that increases stiffness by 0.2% is supposed to count as a success. A paired comparison could cancel much of the variation if the original and changed gear settle in much the same way. We can check that directly.

The [comparison](../configs/sector-restarts.json) uses one edit per parent, the **first letter A** in the original shuffled order on all six [preselected menus](sector-flex.md#which-shapes-and-loads). Keep both opposing arcs. We know which letters the trained players chose, and that many decisions changed on reordering. The selection does not use any score. We fixed it before grading the Sectors spring evaluation or starting the 42-drawing load experiment.

## How many improvements survive?

For each of the twelve comparisons, measure the change relative to the corresponding parent at both 500 and 1,000 pN nm. Do it twice on the **same atoms**, with two routes to the initial relaxed shape.

- Use the direct projected-metric results of the original panel for one route.
- For the other, relax the unloaded drawing with the simple graph metric, then finish the unloaded state with the projected metric. Use that finished state as the zero for all eight signed force probes. Keep the intermediate state and any convergence issues visible.

Count an improvement that reaches **0.2% on all four comparisons**. Show changes from pass to miss, miss to pass, mixed results and unavailable cases. Also show how much the absolute stiffness of each gear moved, so we can tell whether the paired differences are more stable. This test describes twelve related comparisons. Neither route measures the distribution of states at finite temperature.

## How to repeat the comparison

Use the [same force library](sector-flex.md#repeat-the-measurements) and keep both sets of states. The first two commands below run the twelve new calculations and repeat them in a clean process. Store them separately from the original panel. The [audit](../scripts/workshop/check_restarts.py) re-evaluates the internal forces and energy in the finished drawing's site order. It also checks that applying the signed loads used the correct zero.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for op in --record --verify
do
    python scripts/workshop/sector_restarts.py --library "$LIBRARY" "$op"
done
python scripts/workshop/check_restarts.py --library "$LIBRARY" --verify
```

Once both audits and the first panel's results are available, the [grader](../scripts/workshop/sector_restarts_report.py) uses those records and the two saved zeros for every drawing. For fresh reports run with `--record` before `--verify`. Existing files are checked without overwriting them.

```sh
report_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
python scripts/workshop/sector_restarts_report.py --verify \
  --direct-audit "$(report_digest reports/sector-flex-audit.json)" \
  --direct "$(report_digest reports/sector-flex.json)" \
  --restarted "$(report_digest reports/sector-restarts-audit.json)"
```

The [comparison code](../src/atompile/sector_restarts.py) reports the difference between the two relative edit effects in parts per million. It also measures the separate changes in the two absolute stiffnesses, each relative to its own direct value. For a given magnitude, we count how often the paired effect changed less than the average absolute change in those individual measurements. Only resolved comparisons enter the size of the shifts. All twelve enter the count of robust successes.
