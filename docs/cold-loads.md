# Does the extra cold start survive five brake settings?

[Cold Ring](cold-ring.md#does-the-120th-start-survive-direct-contacts) found a wheel that launched 120 of 128 times at 925 pN nm. The earlier winner launched 119 times there, yet only **71** of those starts passed [across five loads](cut-loads.md#which-gear-kept-working-at-every-load). Even a wheel with the same cut at every tooth kept **81**. This raises a practical question. If the load can change after the gear is installed, which tooth pattern should we choose?

## Decide before looking at the four other brakes

Keep the [two finalists](../configs/cold-loads.json) and the existing controls. Each pair weighs 115,570.736 Da. The shaft spacing is 81.5 Å and the axial offset is −5.75 Å. The driver is fixed.

| Follower | Tooth cuts in order | At 925 pN nm | Role |
| --- | --- | ---: | --- |
| Cold | `3222010133011131` | 120 | Primary choice, extra weight on torque starts from rest |
| Equal | `3300101033222033` | 118 | Same search budget with equal weights |
| Previous | `3322010133222233` | 119 | Previous nominal winner |
| Uniform | `0000000000000000` | 111 | Repeated cut |

Cold succeeds on the primary question if it keeps **more than 71** starts. Count a start only when the same opening, motor, direction and initial speed pass every setting at **both** 5 and 1.25 fs. Each of the 16 openings contributes eight starts. Follow the two reverse starts gained at openings 3 and 7 and the forward start lost at opening 3, all from rest under torque control. Equal and Uniform are separate comparisons. The primary choice stays fixed even if another pattern scores higher.

Use nominal opposing torques of 650, 787.5, 925, 1,062.5 and 1,200 pN nm at target speed. Actual drag varies with speed. Use the [original motion and energy checks](cut-loads.md#keep-the-starts-matched), including the 80 eV limit. Compare output and supply on starts that survive for **both** wheels. A stricter win requires more complete starts at each step size and in their intersection, plus more uniform-speed work per unit of supply at each step size. The five measured settings leave intermediate loads untested.

## Reproduce the comparison

The four nominal scores and the full controls were public when we chose the test. Reuse those records. Integrate the remaining **2,048** trajectories with direct contacts in two orders. Compare all recorded values before grading. The [driver](../src/nanollm/workshop/cold_loads.py) checks the earlier observations against their saved reports. The [grader](../src/atompile/cold_loads.py) also checks the known changes at the middle brake.

Use the [native build](../AGENTS.md#checks) and a fresh run directory. For a new run, use a checkout without the two Cold Loads output files. On a checkout with both results, run just `check` to reconstruct the report from the compressed trajectories.

```sh
export PYTHONPATH=src
script=scripts/workshop/cold_loads.py
nominal=e019ed5724b5422143aa63cffdc74da824110cfa5f3f3ab5fbdb66003e29354c
for phase in control measure repeat record verify check
do
    python "$script" "$phase" --nominal "$nominal" --workers 4 --root runs/cold-loads || exit 1
done
```
