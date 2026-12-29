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
