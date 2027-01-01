# How much torque at the same mass?

Take four gear pairs. Each weighs **121,998.151 Da**, just under a budget of 122,000 Da. The original [Four Cuts](four-cuts.md#did-any-nominated-wheel-qualify) test at 1,070 pN nm left all four short of eight passes. If we reduce the applied torque, which wheel works first?

We ask for the **largest tested torque** where every one of eight static load and release tests passes. We keep all successful and failed levels in the results. This experiment measures local bending under force. A motor turning a brake poses a [different question](common-drive.md).

## Four drawings and one extra starting shape

| Name | Carbon paths removed | Who nominated it? |
| --- | --- | --- |
| Shared | 9, 10, 15, 19 | GPT-OSS-120B after self-play, supervised learning, uniform and prior controls |
| Spring | 4, 10, 13, 15 | Spring search |
| Loss | 4, 10, 15, 16 | Prior with unrounded loss |
| Original | 4, 7, 14, 15 | Unmodified GPT-OSS-120B |

The [primary comparison](../configs/tested-torque.json) asks whether Shared passes at a higher level than Spring. A passing level beats no passes. Record a tie when both have the same highest pass or neither has any. Several policies chose Shared, so a win for that drawing would tell us little about the effect of training.

We also retest Original starting from its [second resting shape](second-rest.md), called Shifted here. A previous trial loaded the wheel on the positive 2–6 axis. It failed the recovery test. Use the exact atomic positions and forces after that release. Starting there can change the twist and where the wheel returns. Keep this comparison separate from the four original drawings. It costs a prior loading cycle to reach this state.

## What counts?

1. Begin from the same designated equilibrium for every attempt. Fix the hub and apply torque to two opposing rim sectors. Test four diameters and both signs.
2. Start with **535 pN nm**. Then increase the magnitude to one of **1,000, 1,040, 1,045, 1,050, 1,055, 1,060, 1,065 or 1,070 pN nm** with the same sign. The earlier peak twists informed the range. The grid includes the original nominal 1,000 and the finer five-unit increments near the limit.
3. At each of the two loads require a resolved equilibrium and no damage. At the final load require a twist in the load direction of 20 through 40 millidegrees inclusive, relative to the starting shape. Release directly to zero. Check every atom and the total energy against the original state for this attempt. Allow at most 0.01 Å of displacement and 0.00001 eV of energy change.
4. A stopped, damaged or unresolved attempt gets no pass. Run every scheduled level regardless of earlier results. We make no claim about torques between grid points.

There are **320 paths** per traversal. The [scorer](../src/atompile/tested_torque.py) checks for missing and repeated signs. Each of the 40 signed starts must agree at 535 across every final load. All 24 familiar two-step paths at 1,070 must match their full records from [Load Steps](load-steps.md) and [Second Rest](second-rest.md). These shared controls are counted once. The second traversal reverses trial and sign order on the same Spark.

## Which wheel carried the largest tested load?

**Shared passed all eight directions at 1,060 pN nm.** This was 10 pN nm more than Spring at the same mass. Several players put forward Shared, including self-play and simple controls. The result answers the question about the wheels. The [bidding game](torque-bids.md) tests what each player could predict.

| Drawing | 1,000 | 1,040 | 1,045 | 1,050 | 1,055 | 1,060 | 1,065 | 1,070 | Highest pass in pN nm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 8 | 8 | 8 | 8 | 8 | 8 | 6 | 6 | **1,060** |
| Spring | 8 | 8 | 8 | 8 | 6 | 6 | 6 | 6 | 1,050 |
| Loss | 8 | 8 | 8 | 8 | 6 | 6 | 6 | 6 | 1,050 |
| Original | 6 | 6 | 6 | 5 | 5 | 5 | 4 | 4 | None |
| Shifted | 8 | 8 | 8 | 6 | 6 | 6 | 6 | 6 | 1,045 |

The entries count passes out of eight. On Shared the highest twist rose from 39.92962 to 40.11800 millidegrees between 1,060 and 1,065. Both signs across sectors 2 and 6 then exceeded the limit. The same two signs limited Spring, Loss and Shifted. Spring at 1,055 missed by only 0.02383 millidegrees at its worst sign. The upper limit is a simulation rule. We have no evidence that this small a difference would hold under a change of force field or temperature.

**The starting shape changed the outcome.** Even at 1,000, Original bent too far and failed to return on the positive 2–6 and 3–7 tests. Across 15 missed returns the largest residual displacement always belonged to hydrogen 6,046 and rounded to 0.168613 Å. A sixteenth trial, positive 2–6 at 1,045, stopped on the displacement or coordinate check before release. Shifted passed all eight at that level. The preparation cycle must be accounted for if the machine needs to work from its first use.

Both Spark traversals agreed on the [320 signed paths](../reports/tested-torque.json.gz). The [grades](../reports/tested-torque.json) include 267 passes, 52 completed misses and one stop. An independent count using the signed angle increments, unloaded displacement and energy reproduced all 40 panel scores.

## Reproduce the comparison

Use the [pinned potential and LAMMPS setup](bevel-flex.md#reproduce-the-comparison) from Four Cuts. The [runner](../scripts/workshop/tested_torque.py) reads the original drawings and both earlier force archives. Set `LIBRARY` to the shared library. Run `inputs` to regrade the 24 historical paths without integrating new ones.

```sh
trial=scripts/workshop/tested_torque.py
python "$trial" inputs
for phase in measure repeat record verify
do
    python "$trial" "$phase" --root runs/tested-torque --workers 4 --library "$LIBRARY"
done
python "$trial" check
```

Use a fresh run directory and a working copy without either new result file to record the experiment. Keep all historical inputs. Once the reports are available, `check` regrades their recorded forces and compares the summary bytes. It needs no new simulation.

## Check against the earlier paths

The new reader reproduced all 24 signed grades on the historical two-step paths. For a separate test we reran the positive 2–6 path at 1,070 on Shared and Shifted on the Spark. All recorded values matched the earlier simulations. We published the [players’ torque choices](torque-bids.md) before measuring the seven lower loads.

## Compare the torque levels

[Torque Levels on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/torque-levels) contains 320 scored paths for four gear drawings, all 24 historical controls, two sets of atomic coordinates and forces, and the full record of the bids. Manifest SHA-256 [`5f1d1921633189927f8e74e7def92b1a739c89e6b52199556c5c58f20ae5da9a`](https://huggingface.co/datasets/nicktitterton/atompile/blob/265ac54ba3041e041c61182caede8e36d90f7c58/manifest.json).

One gear, two shapes and one load show why the initial coordinates matter. The historical 1,070 pN nm trials on Original passed four of eight signs. Shifted passed six. It has identical bonds and mass. For **1,228 of 10,095 atoms**, the starting positions differ by more than 0.01 Å. Sixteen moved over 0.1 Å. The largest displacement, 0.168613 Å, belongs to a hydrogen atom at index 6,046 in zero-based follower order. These counts compare local positions directly with the hub fixed.

From a source checkout in the project environment, request just the two atomic states and the 40 level summaries. The states store three positions in Å followed by three bare force components in eV/Å per atom. Only the Original and Shifted starting states have full arrays here.

```sh
export PYTHONPATH=src
python scripts/download_tables.py torque-levels --limit-mb 8 \
  --table states history --table levels test
```

```python
import numpy as np
from atompile import torque_levels as torque

db = torque.evidence("artifacts/tables/torque-levels")
frames = torque.pair(db)
delta = np.linalg.norm(frames["B"][:, :3] - frames["A"][:, :3], axis=1)
print(delta.argmax(), delta.max(), (delta > 0.01).sum())
for row in torque.joined.rows(db, "levels", "test"):
    if row["arm"] in ("original", "shifted"):
        print(row["arm"], row["peak_pN_nm"], row["passes"], row["misses"])
```

For the [bidding game](torque-bids.md#try-it-with-atombench) give a player only `questions bid` or `questions forecast`. The 32 prompts match the original AtomBench exports byte for byte. They exclude Shifted and 1,070 pN nm. These competitors have already seen the other four drawings in Eight Signs. Their challenge is to predict a new loading history. The 224 signed outcomes and 112 model prompt presentations give just four decisions per bidder.

In the full archive, `paths history` holds the 24 prior paths that `paths test` must reproduce. These are a subset of the 320 signed paths. Count them once. Join `paths` and `loads` by `arm`, `peak_pN_nm` and `sign`. Filtering on `bid_case` selects the forecast panel. A stopped increment can have a different `last_load_pN_nm` from the requested signed peak. Missing twists remain null and the attempt fails.

```sh
python scripts/download_experiments.py torque-levels
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c 'from atompile import torque_levels as m; print(m.replay(m.evidence("artifacts/experiments/torque-levels")))'
```

The [reader](../src/atompile/torque_levels.py) and [audit](../src/atompile/torque_replay.py) rebuild the four followers, verify both starting states against their recorded digests, refit the logistic baseline, reconstruct all 34,048 model scores from the table and regrade the load and release records. This takes a CPU with NumPy and PyArrow. The [builder](../src/nanollm/workshop/torque_archive.py) also compares the records against the checkout. The replay uses recorded observations without running GPT-OSS or recomputing atomic forces.
