# Gear Service

Which drawing can both flex under a specified torque and drive a second gear? Compare eighteen hydrocarbon followers mounted on the same S8 driver. The table names stay the same from the compact scores to the per-atom forces. All calculations here are simulations. The static tests hold a follower in a fixture. The motion tests use rigid gears and independent launches from the original drawings.

## Find a gear under a mass limit

Get the [public gear-service tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-service) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py gear-service
```

The `scores/middle` table has just 54 rows. Look for a speed-controlled gear under 129,000 Da. Require all eight quasistatic trials and all 64 speed-controlled starts. Ask for the highest output torque maintained **on the worst launch**, taking the smaller mean torque across both integration steps on that launch. Report ties and leave an unsolved budget open.

```python
from atompile import gear_service as study

db = study.evidence("artifacts/experiments/gear-service")
rows = list(study.results(db))
eligible = [r for r in rows if r["drive"] == "speed" and
            r["mass_mDa"] <= 129_000_000 and r["qualifies"]]
best = max((r["floor_pN_nm"] for r in eligible), default=None)
print(best, [r["gear"] for r in eligible if r["floor_pN_nm"] == best])
assert len(rows) == 54
```

The mass includes both moving gears. A service pass requires **every** requested start on **both** steps, plus all static tests on the same drawing. A torque floor in a row with failed compliance describes motion only. Filter on `qualifies` before ranking. For the diagnostic mean a failed start contributes zero. To require both motors use `drive == "both"` and expect 128 starts per drawing.

## Did a particular start change?

Compare the two patterns under the higher brake setting on the irregular interior. Code 0 through 127 identifies one opening, motor, direction and initial speed. The same code always has the same meaning on every drawing.

```python
from atompile import gear_service as study

db = study.evidence("artifacts/experiments/gear-service")
starts = {(r["gear"], r["code"]): r for r in study.paired(db, "crossed")}
for i in range(128):
    a = starts["free-92-uniform", i]
    b = starts["free-92-indexed", i]
    if a["passed"] != b["passed"]:
        print(i, a["motor"], a["start"], a["passed"], b["passed"])
assert len(starts) == 768
```

| Split | Follower drawings | Brake setting, pN nm | Launches | Paired starts |
| --- | ---: | ---: | ---: | ---: |
| `parents` | 12 | 1,070 | 3,072 | 1,536 |
| `crossed` | 6 | 1,070 | 1,536 | 768 |
| `lower` | 2 | 925 | 512 | 256 |

The two lower-load entries are the **same two search drawings** as `search-296-uniform` and `search-296-indexed` in the crossed split. Their earlier launches come from [Tooth Launches](tooth-launches.md). Use the split as part of the key. These are physical comparison groups. They are public practice data. Keep all related starts, tooth swaps, repeated loads and parent families together when making a training split.

## Check the torque floor at each step

The [Free 92 comparison](crossed-gears.md#what-fits-and-what-turns) gains just over 1 pN nm by switching from the original teeth to uniform 451. Check that rounding and the choice of integration step do not change the result. Use the `plans`, `launches` and `paired` tables.

```python
from atompile import gear_service as study

db = study.evidence("artifacts/experiments/gear-service")
docs, _ = study.plans(db)
for split, gear in [("parents", "free-92"), ("crossed", "free-92-uniform")]:
    by_step = study.reconstruct(db, docs, split)[gear]
    for step, rows in by_step.items():
        speeds = {k: v for k, v in rows.items() if k[1] == "speed"}
        assert len(speeds) == 64 and all(v["ok"] for v in speeds.values())
        print(gear, step, min((v["mean_torque_pN_nm"], k) for k, v in speeds.items()))
```

## Recompute the verdicts

Use the two `loads` splits for the 144 signed pushes. The twelve parent grades come from the [middle load measurements](rim-limits.md) on profile 963. Their original atomic endpoints are in the `rim-limits` edition. Use `plans/settings` to map each short name to its original body key. All six crossed drawings have their own new trial records and unrounded atomic states here.

```python
from atompile import gear_service as study

db = study.evidence("artifacts/experiments/gear-service")
result = study.replay(db)
print(result["primary"], result["transfers"])
print(result["budgets"]["six"]["both"]["budgets_Da"]["126000"])
```

The [reader](../src/atompile/gear_service.py) reconstructs each launch group, a table of successes on the two time steps, all six new static grades and the [mass rankings](crossed-gears.md#what-can-win-a-mass-budget). Use every split except `rotors` and `states` for this replay. The complete raw group digests bind the 1,070 pN nm measurements. The `lower` rows are extracted from the two original archives and checked against their recorded comparisons. The [packager](../src/nanollm/workshop/service_archive.py) also checks every row against those archives.

## Inspect a single atomistic trial

```python
from atompile import gear_service as study

db = study.evidence("artifacts/experiments/gear-service")
stock = study.inventory(db)
trial = next(study.trials(db))
states = list(study.points(db, trial, stock=stock))
assert len(stock) == 19 and len(states) == trial["saved"]
print(trial["gear"], [(p.step, len(p.data)) for p in states])
```

The `gear` column identifies a follower except for S8, the shared driver. The 19 drawings contain 193,262 atoms in total. Each atomic state belongs to its own follower. Coordinates are in Å and forces in eV/Å in the same atom order as the drawing. Every point is checked against its state digest and its predecessor. An unfinished measurement can have no final array. See the trial record for the reason.

## Build and check a copy

After [Service Motion](service-motion.md) and [Crossed Gears](crossed-gears.md), point `RUNS` at the parent of the private `crossed-loads` folder. Use a fresh destination for a build. The full check reads the new arrays from the packaged tables and needs the published input reports.

```sh
python scripts/workshop/pack_service.py build --root "$RUNS" --folder "$NEW"
python scripts/workshop/pack_service.py audit --folder "$NEW" --sha256 "$MANIFEST"
python scripts/workshop/pack_service.py audit --folder "$NEW" --sha256 "$MANIFEST" --verify
```
