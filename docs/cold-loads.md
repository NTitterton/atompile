# Does the extra cold start survive five brake settings?

[Cold Ring](cold-ring.md#does-the-120th-start-survive-direct-contacts) found a wheel that launched 120 of 128 times at 925 pN nm. The earlier winner launched 119 times there, yet only **71** of those starts passed [across five loads](cut-loads.md#which-gear-kept-working-at-every-load). Even a wheel with the same cut at every tooth kept **81**. This raises a practical question. If the load can change after the gear is installed, which tooth pattern should we choose?

[Inspect the four wheels](../site/README.md#under-load) in an offline browser. Follow one opening across all five loads, compare the atoms at the tip and export the measurements.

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

## Which starts survived all five loads?

**Cold kept 78 starts, up from 71 for Previous.** That clears the registered target. **Uniform kept the most, with 81.** The ranking at 925 pN nm reverses when the same opening, direction, drive and initial speed have to work across all five brakes.

| Wheel | 650 | 787.5 | 925 | 1,062.5 | 1,200 | Same starts at all five | Speed / torque |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 82 | 109 | **120** | 113 | 111 | 78 | 64 / 14 |
| Equal | 85 | 100 | 118 | 113 | 111 | 77 | 64 / 13 |
| Previous | 81 | 104 | 119 | 111 | 111 | 71 | 64 / 7 |
| Uniform | 88 | 111 | 111 | 111 | 112 | **81** | 63 / 18 |

The five brake columns give passes out of 128 on both time steps. The final column splits the complete starts by motor type. With Cold in place of Previous there were 14 gains and seven losses across the five brakes, all on torque starts. The two reverse starts recovered at 925 failed to transfer across the full range. Opening 3 passed only the three highest ratings and opening 7 only 925. The forward start lost at opening 3 had already failed at 650 on Previous.

### What if we keep just one time step?

| Wheel | At 5 fs | At 1.25 fs | At both |
| --- | ---: | ---: | ---: |
| Cold | 86 | 81 | 78 |
| Equal | 77 | 82 | 77 |
| Previous | 76 | 81 | 71 |
| Uniform | 82 | 89 | 81 |

Cold gained ten complete starts over Previous at 5 fs, yet tied it at 1.25 fs. On their 64 common complete starts, the fraction of supply converted into uniform-speed brake work improved by about 0.79 percentage points at each step. The tie means **Cold missed the stricter goal**. Equal, a secondary comparison, gained one start at each step and six in the intersection. It also improved the work fraction. Neither search beat Uniform across the five brakes.

The [records](../reports/cold-loads.json.gz) agreed in both orders on the Spark. Each traversal took 693,504,000 integration steps. A separate count from both new and reused records recovered all 5,120 motor decisions in the [report](../reports/cold-loads.json). No mechanically successful run exceeded 80 eV. The comparison covers the five sampled ratings on this fixture.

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

## Replay all eight wheels

[Brake Tolerance on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/brake-tolerance) contains all ten measurements per start on eight wheels. The verified manifest SHA-256 is [`93383cb73851476594d0b3d1d140bdb7841bc73bb939696ae0ecd996a3d9b1fd`](https://huggingface.co/datasets/nicktitterton/atompile/blob/a01e06aff3a7e0fe99ec01e7084340a90fac97ca/manifest.json). Download the small coverage table to compare the eight patterns without retrieving all the trajectories.

[Brake Tolerance](../src/atompile/brake_tolerance.py) brings the [six original wheels](cut-loads.md) and the two later additions into one comparison. The two shared controls appear once. All 10,240 trajectories reached the end of their scheduled interval. Of those, 8,559 passed the motion and energy checks. Across the 5,120 pairs of step sizes, 195 disagreed. An individual failure can violate several limits.

```sh
python scripts/download_tables.py brake-tolerance --table coverage results --limit-mb 5
```

```python
from atompile import brake_tolerance as bt

db = bt.evidence()
print(bt.contrast(db, "previous", "cold", [925]))
print(bt.contrast(db, "previous", "cold"))
print(bt.contrast(db, "cold", "uniform"))
```

At 925 pN nm the new starts for Cold are 31 and 63, with 30 lost. Over all settings, 64 starts work on both Previous and Cold, 14 on Cold alone and seven on Previous alone. The two brake endpoints can be selected with `[650, 1200]`. Bits zero through four in `together` give agreement on a pass in order of increasing load. The value 31 means all five bits are set. Use `at_5fs` and `at_1p25fs` to recover their separate decisions.

For individual launch records and drawings, retrieve all the tables.

```sh
python scripts/download_experiments.py brake-tolerance
```

```python
from atompile import brake_tolerance as bt

db = bt.evidence("artifacts/experiments/brake-tolerance")
lab = bt.geometry(db)
wheel = lab.follower(bt.NAMES["cold"])
print(wheel.signature(), lab.driver.mass_mDa + wheel.mass_mDa)
for row in bt.flights(db, "cold", start=63):
    print(row["brake_pN_nm"], row["step_fs"], row["passed"], row["failures"])
proof = bt.replay(db)
print(proof["status"], proof["split"])
```

The reader reconstructs the two full scoring reports from the launch summaries and verifies the atom and bond signatures against the reference drawings. It uses saved simulator outputs. The measurements cover five discrete settings of a viscous brake. A pass at both ends of an interval leaves its interior open.

The [third-step study](brake-steps.md) checks all 159 qualifying starts on Cold and Uniform with a smaller time step. It also returns to each disputed trial on the eight wheels.
