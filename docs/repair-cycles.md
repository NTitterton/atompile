# Repair Cycles

Each of these four edits moved eight carbon atoms to new sites in a gear. The four wheels passed the same 24 pushes in [independent tests](steady-patch.md). What if each release becomes the starting point of the next push? The [two paths](repair-sequences.md) use exactly the same loads in opposite orders. Both begin without a preparation pulse.

## Track the repaired rim

The smallest download covers 96 pushes. Each row describes one signed torque, including the return after release. Select edit 19, which had the largest twist margin in the independent screen.

```sh
atompile download repair-cycles --table cycles descending --limit-mb 3
```

```python
from atompile import repair_cycles as cycles

db = cycles.evidence("artifacts/tables/repair-cycles")
for step in cycles.cycles(db, "descending"):
    if step["role"] == "edit-19":
        print(step["index"], step["axis"], step["torque_pN_nm"],
              step["deflection_mdeg"], step["drift_A"], step["after"])
```

For each of the 24 steps, `return_A` compares the released positions with those just before the push. `drift_A` measures the largest atomic shift from the beginning of the path. Both use Å. A step passes mechanically when both the [local and cumulative tests](repeated-loads.md#follow-a-release) pass. The independent result is always true because we selected these repairs after that test.

The shape test uses all 406 pair distances between the [same 29 sites](rim-patch.md#find-the-same-patch-across-drawings). A is the starting patch of the parent. B is its displaced shape. The two `distance_from_` columns report distances in that 406-dimensional space at release, divided by the distance between A and B. They are dimensionless.

* `before`, `loaded` and `after` give the nearest reference within 0.25. Values outside both regions are `other`. A missing state has no distance.
* `passed` records the mechanical decision. `patch_pass` requires a return to A. The shape during the push is diagnostic only.
* To qualify, an edit needs all 48 mechanical passes plus A at both starts and after every release. A stopped path retains its remaining requests as failures.

## Check both paths

Get the [public repair-cycles tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-cycles) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py repair-cycles
```

Use the full release for the remaining examples. The full download goes under `artifacts/experiments`. Table downloads stay under `artifacts/tables`. For the first example alone you can omit the drawings and full states. Keep `plans`, `references` and both splits of `trials` and `cycles`. The reader also checks that each path starts with the exact first load and release from the independent experiment.

```python
from atompile import repair_cycles as cycles

db = cycles.evidence("artifacts/experiments/repair-cycles")
grade = cycles.replay(db)
print("All mechanical tests", grade["full"])
print("With patch recovery", grade["stable"])
```

Read the complete history of one wheel and verify the 29 extracted positions against the full arrays. `level` in a trial identifies the edit. Offsets into `states` start at zero for each path order. Each atom has three positions in Å followed by three forces in eV/Å. The follower is isolated in this calculation. Its driver counts toward pair mass and has a drawing in `rotors`.

```python
from atompile import repair_cycles as cycles

db = cycles.evidence("artifacts/experiments/repair-cycles")
trial = next(t for t in cycles.trials(db, "ascending") if t["level"] == "edit-19")
for state in cycles.points(db, trial):
    print(state.name, state.step, state.data.shape, state.record["state_sha256"][:12])
```

## Rebuild the tables

Follow [the simulation instructions](repair-sequences.md#repeat-the-experiment). Use `scripts/workshop/pack_cycle_states.py build --root` with the parent directory of `repair-sequences`. Supply `audit --sha256` with the new manifest digest, then repeat with `--verify`. The audit visits every state. Neither a model nor a force solver is needed to read the released tables.

Keep the four related edits with their common parent, the selection screen and both path orders in any downstream split. These are public practice measurements of static relaxation in AIREBO. They provide no independent model test or lifetime estimate.
