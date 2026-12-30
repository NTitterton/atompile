# Do irregular teeth help between the sampled angles?

On [480 requests](whole-pattern.md#did-the-teeth-need-to-repeat), choosing each tooth separately always beat the best repeated cut on mean squared torque error. The advantage averaged 2.60%. Every winner used all sixteen tooth positions before its pattern repeated. The question is whether the designers found a smoother gear **or** a gear that happens to run smoothly at the 256 positions we measured.

## Keep the winners and move the measuring points

At each of 32 shaft settings, keep the 15 overlapping bands of eight signed loads. Compare the same two winners on every request, without retuning the cuts, mounting or loads. Both winners were chosen with the original measurements in hand. These are engineering controls. The language model and simpler policies took part in the [same evaluation](whole-pattern.md#did-self-play-improve-the-complete-gear).

The original 16 angles in each driver pitch gave 256 angles over a complete turn of the follower. Subdivide each interval into eight equal steps. **The primary test uses only the seven new positions per interval.** That makes 1,792 positions. Compare both mean costs using the same lag, support, clearance and failure rules. Count a tie separately and report every failed pose. The pass criterion for the claim of a smoother pattern is a lower aggregate mean cost at the added positions. Each of the 480 requests counts equally.

For a second comparison train the optimizer on successively finer grids. Number each interval's measurement positions 0–7, with the original measurement at 4. In the table, each position occurs 16 times per driver pitch. The final column gives the positions reserved for a common test.

| Angles used for design per pitch | Positions used for design | Positions reserved |
| ---: | --- | --- |
| 16 | 4 | 1, 3, 5, 7 |
| 32 | 0, 4 | 1, 3, 5, 7 |
| 64 | 0, 2, 4, 6 | 1, 3, 5, 7 |
| 128 | All eight | None |

At each resolution optimize a single repeated tooth, a repeated group of four, and all sixteen teeth. The unrestricted optimizer can recover any shorter period. No extra credit for irregularity. The last row is a hindsight comparison, since the optimizer has now seen every angle. Report the average cost and the average of the largest of eight costs on each question. Each load stays fixed over a turn.

## What could explain a difference?

Use the [same interpolation](../src/nanollm/workshop/pattern_forces.py) over 701 lag samples at every resolution. This isolates the effect of angular spacing. For 32 earlier full assemblies compare those interpolated values with the available bisections at the same angles. The [plan](../configs/angle-transfer.json) records that we already knew those checks and an earlier [sampling reversal](mixed-teeth.md#what-happened-between-the-sampled-angles) on a different mounting.

Adjacent torque bands share six of eight loads. All requests share a hollow body and the same four possible cuts at each tooth. This study measures smoothness on a rigid stationary calculation. Launch reliability, useful work and response under a flexible load have separate tests.

## How many teeth can affect an angle?

We bounded the region of possible contact with a solid disk enclosing the entire driver and the closest allowed test or training mounting. For each variable atom we took its closest possible approach over the continuous lag interval. At 948 angular positions only three consecutive teeth at most can matter. At the other 1,100 the bound allows four. The core stays more than 15.45 Å away against a 10.2 Å contact cutoff.

The [new lineup](../reports/angle-transfer-plan.json) includes all 32 installations on each of the seven added phases. Across each 256-angle phase, [the calculation](../src/nanollm/workshop/angle_tables.py) stores the error at every assignment of cuts that can matter, at all 36 signed test torques. Adjacent requests can share the same torque reading. To check that the order of evaluation has no effect, repeat the entire calculation in a new process, visiting angles in the opposite direction. Keep the original phase-four table files unchanged.

Use the same [compiled contact kernel](whole-pattern.md#how-do-we-know-the-torque-tables-agree) as for the original table files under `ORIGINAL`. Give the new tables their own directory under `ANGLES`. Use `--record` before `--verify` for plan and pack on a fresh run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
script=scripts/workshop/angle_tables.py
python "$script" plan --verify
plan=b9864bd97c5df31415e3d979ffd52209be87fcb190129889d1c1379a0af5a338
set -- --plan "$plan" --prior "$ORIGINAL" --root "$ANGLES" --workers 2
python "$script" measure "$@"
python "$script" repeat "$@"
python "$script" pack "$@" --verify
```

## How to read the comparison

The [score reader](../src/atompile/angle_transfer.py) retains one record per request. `frozen` maps all 19 original methods to the original drawings. `optima` records the selected design, the sum across eight loads and the number of rejected lower or tied candidates for each period constraint and design grid. See the [exact optimizer](../src/atompile/pattern_teacher.py). Another nine entries per request cover the three denser searches. They can coincide with each other or with previous submissions.

For each distinct word, `scores` gives eight rows in order of phase. A row holds eight sums of squared ticks over 256 angles, followed by total failed and clipped counts. Use the eight torques in request order. Sum each column across the desired phases before taking the largest or the mean. Divide by the number of phases, by 256 and by 1,000 squared to recover cost in (pN nm)². Never take a new worst load at each phase. Relative change is the change in the **total** divided by the reference total.

Before opening the seven new sets of measurements, we tested [the grader](../src/nanollm/workshop/angle_transfer.py) by repeating the original measurements at all eight phases. All 22 original summaries including three averages over seeds returned unchanged. On a real archived panel, both optimization directions also returned the same designs and scores for all 15 bands. These are software checks. They do not tell us which pattern will perform better on new angles.

## Did the advantage survive?

**It reversed.** The unrestricted optimizer lowered mean squared torque error on all 480 original requests. At the seven added positions per interval the same designs lost to the corresponding repeated cut on 462 requests. The mean changed from **2.60% lower** at the original positions to **5.03% higher** at the new ones. Group the overlapping requests by mounting and the unrestricted gears still lost at 31 of 32. The average worst-load error was 4.40% higher at the new positions.

The [results](../reports/angle-transfer.json) separate this test of the previous drawings from a second question. Can we choose more reliable shapes by using more angles in the first place? Train three times and keep the **same four odd phases** for all three checks. Each row compares the two winners chosen on its own design grid, then measured on that common test grid. A negative difference favors the unrestricted drawing. Both cost columns are means in (pN nm)².

| Design angles per pitch | Design difference | Unrestricted test cost | Repeated test cost | Test difference | Lower unrestricted cost |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | -2.6016% | 31,878.93 | 30,636.04 | +4.0569% | 18/480 |
| 32 | -0.1790% | 30,666.54 | 30,634.48 | +0.1047% | 328/480 |
| 64 | -0.0705% | 30,612.57 | 30,634.18 | -0.0706% | 480/480 |

At 32 angles, many small wins still gave a loss in total. At 64 angles the improvement generalized to all 480 comparisons, with 28 different unrestricted winners. **433 of the 480** used all sixteen teeth before repeating. All 480 also beat the respective period-four winners, by 0.0396% on average. These are exact comparisons within the interpolated contact tables.

A better **mean** can still leave a worse load. At 64 angles the unrestricted gear had the lower **maximum across eight loads** on only 152 of 480 reserved comparisons. Its average maximum was 32,244.22 against 32,259.37 for the repeated cut. There were no missed or clipped observations on the selected designs. Doubling the resolution again gives a 0.0705% mean advantage on all angles, including those used for design.

## What about the language model?

Rescore the unchanged [Whole Pattern proposals](whole-pattern.md#did-self-play-improve-the-complete-gear). These are the original and seven new phases from the primary test. Each learned row averages three seeds. Only the last two rows had access to the original evaluation measurements for each request.

| Drawing | Mean, original | Mean, new | Worst, original | Worst, new |
| --- | ---: | ---: | ---: | ---: |
| GPT-OSS-120B | 29,988.31 | 30,738.52 | 33,284.54 | 32,611.36 |
| Supervised | 32,862.27 | 32,567.17 | 35,734.17 | 34,918.35 |
| Uniform opponent | 31,240.85 | 31,198.51 | 33,890.71 | 33,431.95 |
| Self-play | 31,787.77 | 31,476.27 | 34,510.53 | 33,813.45 |
| Single fixed cut | 29,981.03 | 30,727.84 | 33,306.89 | 32,571.08 |
| Repeated cut chosen for each request | 29,955.90 | 30,733.17 | 33,018.03 | 32,828.78 |
| Sixteen cuts chosen for each request | 29,176.57 | 32,280.54 | 31,866.03 | 34,273.93 |

Self-play still improves on its supervised starting point and still trails the uniform opponent and unchanged base. The lower mean error for the fixed cut than for the unrestricted optimizer on the new phases illustrates the cost of fitting a coarse reward. The torque bands stayed fixed throughout this comparison.

### Check the result

Both traversals produced the same [224 new blocks](../reports/angle-tables.json). At two phases with direct full-assembly references, the largest differences from interpolation were 0.334 and 0.252 pN nm, with no change in stop status among 131,072 comparisons. This checks interpolation at those angles only. Neither method resolves the continuous maximum between samples.

The first command checks the [saved scores](../reports/angle-transfer.json.gz). The second also needs the original and new angle tables and repeats the optimization in reverse order.

```sh
plan=b9864bd97c5df31415e3d979ffd52209be87fcb190129889d1c1379a0af5a338
tables=81bb42743c1221e06b1ce48869f77867cc3edc1ddfdd194a2b5a0a2074ba28ac
script=scripts/workshop/angle_transfer.py
python "$script" --plan "$plan" --tables "$tables" --check
python "$script" --plan "$plan" --tables "$tables" --verify --root "$ANGLES" --prior "$ORIGINAL"
```

## Try a different set of angles

Get the [public rim-angles tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-angles) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py rim-angles
```

First try the original measurements. For the first installation and load band, the best repeated cut is 1, at **23,600.18** (pN nm)². The gear `1111011111210110` reaches **23,388.89** on the same grid. Each number is the mean over eight loads, then rounded. We can reproduce both from the phase-four contact assignments alone. The original grid is also available in [Whole Pattern](pattern-tables.md).

The [reader](../src/atompile/rim_angles.py) needs the installation index `settings/test`, the balance list `excluded/geometry` and the angle shards `panels/test`. The physical row offset for site `s` and phase `p` is `256 * (8*s+p)`. Each shard has exactly 256 rows. At a given angle the values depend on only a few teeth. This is what lets the archive score a completely new pattern.

```python
from pathlib import Path
from atompile import rim_angles as a

db = a.evidence(Path("artifacts/experiments/rim-angles"))
blocked = a.archive.exclusions(db)
coarse = a.read(db, 0, (4,))
repeated = a.design(coarse, 0, blocked, period=1)
free = a.design(coarse, 0, blocked)
assert repeated["word"] == "1" * 16
assert free["word"] == "1111011111210110"
for choice in (repeated, free):
    print(a.score(coarse, choice["word"], 0, blocked))
```

Keep both drawings fixed. Now score each on just the seven added phases. For the second experiment, train on the even phases and set aside all the odd ones. The same torque band is used throughout. Numbers are in (pN nm)². The angular samples share the same geometry, so this measures sensitivity to sampling, not transfer to new shafts.

```python
extra = a.read(db, 0, a.study.UNSEEN)
for choice in (repeated, free):
    value = a.score(extra, choice["word"], 0, blocked)
    print(choice["word"], value["angles"], value["mean"], value["worst"])

design_grid = {p: (coarse | extra)[p] for p in a.study.GRIDS["quadruple"]}
unseen = {p: extra[p] for p in a.study.ODD}
best = a.design(design_grid, 0, blocked)
print(best["word"], a.score(unseen, best["word"], 0, blocked))
```

The optional `choices/test` table records the 28 submissions per request. Three of the original 19 are the exact optima using the original angles. There are nine more optima on successively denser angles. Use `a.choices(db, 0)` for the first request and `a.study.phase_totals(row["scores"], a.study.ODD)` on one of its rows for the four reserved phases. Selecting a gear on all eight phases uses those answers.

### Compare the fixed gears

The other two tables, `mounts/fixed` and `pairs/fixed`, belong to the [separate crossed experiment](fixed-rim.md#which-change-reversed-the-result). Each of 128 installations has two full drawings in order `a.WORDS`, 1,024 ordered angles and all 74 signed torques in `a.LOADS`. The first 64 sites use the old offsets. The remainder use the fresh ones. The first 38 torques come from the old grid and the remaining 36 from the fresh grid.

```python
import numpy as np

mounts = a.manifest(db, "mounts")
for i in (21, 64 + 28):
    ticks = a.pair(db, i, mounts=mounts)
    original = ticks[:, ::4, :38]
    fresh = ticks[:, 1::2, 38:]
    for panel in (original, fresh, ticks):
        per_load = a.c.square(panel).sum(axis=1) / (panel.shape[1] * 1000**2)
        print(i, panel.shape, np.max(per_load, axis=1))
```

Each printed maximum is for **one installation**. Take the largest across all 64 in the same group to reproduce the experiment. Keep the order of operations. Holding one signed load over a turn answers a different question from allowing the load to change at every angle.

The [exporter](../scripts/workshop/pack_angles.py) rebuilds all panels with `build --root "$ANGLES" --parent artifacts/experiments/whole-pattern --cross "$WORK/cross" --folder "$OUT"`. Use a new output path in a checkout without the destination dataset and audit receipts. To replay an existing copy run the check from the repository root.

```sh
folder=artifacts/experiments/rim-angles
pin=$(python -c 'import json; print(json.load(open("reports/rim-angles-dataset.json"))["sha256"])')
python scripts/workshop/pack_angles.py audit --folder "$folder" --sha256 "$pin" --verify
```
