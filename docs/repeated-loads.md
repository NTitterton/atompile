# Repeated Loads

Does the next push start from the same shape? Use the same diamond follower twice. One run starts from the original relaxed coordinates. The other starts from the released state of one deliberate negative 1,265 pN nm pulse on sectors 0 and 4. The first run may change its resting shape under load. Keep the starting reference for each run even if a later release misses.

## Follow a release

Start with the compact table of [load sequences](load-sequences.md). Six test entries face 24 signed loads in decreasing order. A second run reverses the entire sequence. Each starts from its own copy of the initial reference. The 288 rows include every planned step, even after an unresolved load or release stops measurement.

```sh
atompile download repeated-loads --table cycles descending --limit-mb 3
```

```python
from atompile import repeated_loads as runs

db = runs.evidence("artifacts/tables/repeated-loads")
for step in runs.cycles(db):
    if step["role"] == "prepared":
        print(step["index"], step["axis"], step["torque_pN_nm"],
              step["return_A"], step["drift_A"], step["passed"])
```

| Field | Meaning |
| --- | --- |
| `independent` | Whether this push passed in isolation from a fresh copy of this role's initial state |
| `attempted` and `resolved` | Whether the path reached this step and whether both equilibria were resolved |
| `local` | Passes the twist and return tests using this step's own start |
| `return_A` and `drift_A` | Largest atomic shift after release from this step's start and the path's start respectively, in Å |
| `within` | Passes the cumulative displacement and energy checks against the original path reference |
| `passed` | Both local and cumulative requirements hold |

A resolved miss still supplies the next starting coordinates. A stopped trial leaves missing measurements null. Limits apply to all atoms in the fixed frame. No alignment, recentering or replacement of a failed reference occurs. Use 20–40 millidegrees, 0.01 Å and 0.00001 eV as in the [protocol](../configs/load-sequences.json).

The untreated and prepared entries share a carbon set, so use `role` as well as `gear`. The other entries are repair 63 selected by the players, the regular 96% drawing, the light 92% drawing and the solid interior with profile 963 teeth.

## Recover all grades

Get the [public repeated-loads tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/repeated-loads) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py repeated-loads
```

Use the full release for the remaining examples. The full download goes under `artifacts/experiments`. Table downloads stay under `artifacts/tables`. For a smaller download the replay needs all the tables except `rotors` and `states`. The separate [steady patch study](steady-patch.md) retests four modifications that previously returned to shape A. It starts each load from a fresh copy. Those 96 independent cases include four screening observations seen during selection. Keep this analysis separate from [the original model comparison](gear-recovery.md).

```python
from atompile import repeated_loads as runs

db = runs.evidence("artifacts/experiments/repeated-loads")
sequences, patches = runs.replay(db)
for role, row in sequences["results"].items():
    print(role, row["passes"], "of 48", row["prepared_steps"], "preparations")
print("All independent static tests passed", patches["full"])
print("Also stayed in the original patch after release", patches["steady"])
```

For an atom-level check, `trials` records the first state and number saved for each trajectory. In sequence trials the `level` column identifies the role. In the separate steady trials it identifies the torque level. The two orders have their own state offsets. Arrays give positions in Å and forces in eV/Å. The driver contributes to pair mass, while the arrays follow the follower alone.

```python
from atompile import repeated_loads as runs

db = runs.evidence("artifacts/experiments/repeated-loads")
trial = next(x for x in runs.trials(db, "descending") if x["level"] == "prepared")
for point in runs.points(db, trial):
    print(point.name, point.step, point.data.shape, point.record["state_sha256"][:12])
```

Keep entire gear families and trajectories together in any later split. The measurements are public practice data from quasistatic AIREBO simulations on one machine. The two orders are controlled perturbations. Neither one establishes endurance, continuous rotation or thermal stability.

## Rebuild

The [archive script](../scripts/workshop/pack_sequences.py) takes `build --root` with the original parent directory of `load-sequences` and `steady-patch`. Point `audit --sha256` at the resulting manifest digest and add `--verify` for a repeat. The audit recovers the original state order, predecessor hashes, signed load checks, cumulative drift, and local shape markers.
