# Trim Repairs

How much more carbon can you remove before a wheel twists too far? Once it does, can moving a short chain restore its stiffness without adding mass? The [higher-load study](trim-service.md) tests thirteen unique trims. The [repair study](trim-exchange.md) moves carbon on two of those trims. Each row uses the original tooth profile 963.

## Compare the five methods

Get the [public trim-repairs tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/trim-repairs) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py trim-repairs
```

For the smallest transfer, obtain just `decisions/selected`. Two parents times five methods give ten rows. Some methods nominated the same change. Across both parents there are seven distinct child drawings.

```python
from atompile import trim_repairs as study

db = study.evidence("artifacts/experiments/trim-repairs")
votes = list(study.nominations(db))
assert len(votes) == 10 and len({r["gear"] for r in votes}) == 7
for r in votes:
    print(r["gear"], r["method"], r["before"], r["after"], r["repaired"])
```

`before` and `after` count passing signed pushes out of eight. `gained` and `lost` preserve which directions changed. A repair must start with a failing wheel and end with all eight passing. The two model methods use the three nominated designer seeds for each training regime. The other three use the fixed prior, the raw change estimate and the full spring calculation.

## Reconstruct one exchange

The test starts with a pair weighing 122,294.479 Da at step 34 or 121,972.113 Da at step 39. The option list retains the candidates after removing earlier training pairs and invalid edits. It contains **247** legal changes. Only seven have a physical child measurement. Unchosen edits have no label.

```python
from atompile import trim_repairs as study

db = study.evidence("artifacts/experiments/trim-repairs")
options = list(study.offers(db))
assert len(options) == 247
q = next(r for r in options if r["parent"] == "both-34" and r["move"] == 42)
assert q["methods"] == ["prior", "estimate"]
print(q["remove"], q["fill"], q["forecast_mdeg"])
doc, _ = study.plans(db)
start = set(doc["plan"]["drawings"][q["parent"]]["removed"])
child = (start - set(q["fill"])) | set(q["remove"])
record = doc["repairs"]["drawings"][q["measured"]]
assert sorted(child) == record["removed"]
```

`remove` and `fill` use the original follower carbon IDs. Keep those IDs separate from the atom indices in an edited rotor. Each revised drawing has its own hydrogen caps. `estimate_ppm` is a first-order estimate. A positive `forecast_mdeg` means the spring model expects the worst twist to fall inside the 20–40 millidegree window. Neither number measures whether the wheel will recover after release.

## Follow a physical test

The `trials` and `states` splits correspond to thirteen `trims` and seven `repairs`. A state contains positions in Å and forces in eV/Å, in the order of its geometry table. A trial has at most seventeen saved states. Use `loads` to inspect all 160 signed outcomes, including unresolved cases. Use `compliance/middle` to see which drawings went on to a separate rigid drive test.

```python
from atompile import trim_repairs as study

db = study.evidence("artifacts/experiments/trim-repairs")
stock = study.inventory(db)
assert len(stock) == 21
trial = next(study.trials(db, "repairs"))
positions = list(study.points(db, trial, stock=stock))
assert len(positions) == trial["saved"]
for state in positions:
    print(state.step, len(state.data))
```

## Recheck the mass budget

The drive panel contains the two mandatory probes and any additional lightest trim tied for a complete static pass. The separate [Exchange Drive](exchange-drive.md) study tests the step 34 children in motion. Those launches are outside this package. Motion uses the original coordinates of each selected pair in a rigid model. The independent AIREBO tests push and release one flexible follower. Combining these grades does not establish that a flexible assembly can sustain operation.

```python
from atompile import trim_repairs as study

db = study.evidence("artifacts/experiments/trim-repairs")
for r in study.results(db):
    if r["drive"] == "both" and r["qualifies"]:
        print(r["gear"], r["mass_mDa"] / 1000, r["floor_pN_nm"])
result = study.replay(db)
print(result["static"]["all"])
```

`replay` uses all tables except `rotors` and `states`. It checks the identity of each proposal, the load grades, all 128 starts on both integration steps and the decision to test a trim in motion. To compare against twelve earlier controls, add the [Gear Service](gear-service.md) plans and the `parents` splits of `launches` and `paired`. This avoids counting their launches twice in AtomPile.

```python
from atompile import gear_service, trim_repairs

db = trim_repairs.evidence("artifacts/experiments/trim-repairs")
original = gear_service.evidence("artifacts/experiments/gear-service")
comparison = trim_repairs.joint(db, original)
print(comparison["budgets"]["pooled"]["both"]["matched"])
```

## Rebuild the tables

Use the [packager](../src/nanollm/workshop/trim_repair_archive.py) after completing both studies. Set `RUNS` to the parent of the original `trim-loads` and `trim-exchange` directories. Build in a fresh location. Set `MANIFEST` to the returned digest.

```sh
python scripts/workshop/pack_trim_repairs.py build --root "$RUNS" --folder "$NEW"
python scripts/workshop/pack_trim_repairs.py audit --folder "$NEW" --sha256 "$MANIFEST"
python scripts/workshop/pack_trim_repairs.py audit --folder "$NEW" --sha256 "$MANIFEST" --verify
```

Keep the [source license](../third_party/Diamond_Machine_Parts.LICENSE) and provenance with all drawings. Use the [CPU reader](../src/atompile/trim_repairs.py) with the saved choices. Access to GPT-OSS is optional for replay.
