# A free gear rim at its operating limits

This AtomPile edition lets you choose a compliant gear, see how its interior evolved and recover the forces and positions that determined a pass. It uses the same hub and outside load sites on the fixed-tooth drawings. A lighter gear can bend too much under one torque. A stiffer one can bend too little under another. A return to the unloaded position is a separate test.

The [measurement code](../scripts/workshop/pack_limits.py) and [reader](../src/atompile/rim_limits.py) are available. The six panels include 486 planned signed tests on 56 trials.

**Which control passed at 1,265 pN nm?** The released card calls it “intact” because the interior is solid. The [drawing](five-loads.md#which-parts-count) uses tooth profile 963, the same trimmed teeth as the lighter candidates. Its pair mass is 136,335.168 Da. The unmodified pair weighs 141,525.280 Da and falls outside this size limit.

## Find the lightest working shape

Get the [public rim-limits tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-limits) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py rim-limits
```

Suppose the designer must save at least 8% of the pair mass. The machine must work at the middle and high torque, on all four axes and both signs. Which of the ten search nominees qualifies? For scoring on a CPU use `plans/settings`, `trials/opposed`, `trials/service` and `loads/service`. Get a trusted manifest digest from the published release or from your own build first.

```python
import json
from pathlib import Path
from atompile import rim_limits as gear

pin = json.loads(Path("reports/rim-limits-dataset.json").read_bytes())["sha256"]
db = gear.evidence(Path("artifacts/experiments/rim-limits"), sha256=pin)
answer = gear.design_event(db, savings=8, levels=("middle", "high"))
print(answer["required_pN_nm"], answer["limit_mDa"] / 1000)
print(answer["qualifying"], answer["lightest"])
```

An empty list means no nominee passes. The full 64-character string identifies the carbon sites removed from the follower. Each finalist competes wherever its **actual** pair mass fits. Set `method="ring"` or `method="free"` for one search method. Omit `levels` to require all three settings. The two calibration drawings never compete. The cap includes the common driver and every hydrogen.

## Which way does the rim move?

The [load table](../src/atompile/rim_limits.py) separates each signed push from the rest of the sequence. Torque is in pN nm. Multiply the eight integer shares by 10⁻⁹ to obtain the applied fractions. `04`, for instance, splits the load equally between sectors 0 and 4. The [state reader](../src/atompile/limit_states.py) can recompute every sector’s displacement in millidegrees. The weighted displacement **along** the applied force must be at least 20 and at most 40. Preserve the sign when comparing the projections against the stored positive deflection.

| Split | What changes | What to look for |
| --- | --- | --- |
| `opposed` | [Four familiar bodies](opposed-loads.md) | Test each signed pair. The extra spread over eight sectors does not count toward a pass. |
| `conditioned` | [Same preparation on two bodies](conditioned-rim.md) | Each new zero is the exact release from the negative push on sectors 0 and 4 in `opposed`. Keep the two experiments together. |
| `paths` | [Ten designs](load-paths.md) nominated with a spring model | At 1,000 pN nm compare free cuts with repeated openings. Check all 2,304 attempts using `gear.selection(db)` and the `proposals/search` table. |
| `service` | [Three common torques](service-loads.md) on the same nominees and two controls | Test predicted decisions, measured passes and pair mass. A pass at the highest sampled torque need not include a pass at a lower one. |
| `threshold` | [Four nearby integer torques](rim-thresholds.md) per drawing | For three earlier bodies check the allocations designed to cancel lateral force. |
| `precision` | [Force convergence](torque-precision.md) on one of the threshold cases | Repeat readings at tighter force tolerances. The load rows have no return or overall grade. No new unload was measured. |

Use `gear.grade(db, split)` for the same aggregate decisions as the reports. Include the trials and loads for that split, plus `plans/settings`. Both `service` and `conditioned` need the `opposed` trials. For `precision`, add the `threshold` trials. Each call reconstructs all measurements in that panel from the scalar records. The `prediction_mdeg` column is a calibrated spring prediction in service, the linear response forecast in threshold and the earlier reading at standard tolerance in precision. A missing prediction is null.

## Inspect the 409 pN nm decision

Use `rotors/geometry` and `trials/threshold`. The state offsets refer to whole arrays within `states/threshold`, including the common zero.

```python
from atompile import limit_states

trial = next(t for t in gear.trials(db, "threshold") if t["gear"] == "reinforced")
print(trial["first_state"], trial["saved"])
points = {p.name: p for p in limit_states.points(db, trial)}
for name in ("409", "-409"):
    p = points[name]
    angle = p.projections() @ p.shares / 1e9
    print(name, abs(angle), 40 - abs(angle))
    print(points[name + ".off"].record["energy_eV"] - points["zero"].record["energy_eV"])
```

The positive push misses by about 0.00143 millidegrees. The negative one stays inside by about 0.00069. Each starts from `zero`. A release begins at its own loaded position. For a release, `p.projections()` still compares against the common unloaded pose. The recorded solver displacement compares against the preceding loaded pose. The precision study compares each continued reading with its unloaded reference at the same tolerance. Both fresh pushes use the most tightly relaxed unloaded reference.

The array `p.data` contains one row per atom, three coordinates in Å and three internal force components in eV/Å. The support and external field are separate from the saved forces. Use `p.ase()` with ASE installed to export an atomic configuration with force labels. The driver is present only as a drawing and for mass accounting. These tests do not measure rotation through a mesh.

## Keep related measurements together

The same geometry can appear in different experiments and at multiple loads. Use the full drawing digest for identity. Neighboring force tolerances and the poses that start a continuation are dependent measurements. Keep them, both torque signs, all releases and all related proposals in the same data split. The public tests are practice material. For prospective scoring freeze new drawings and loads before any measurements are disclosed.

## Rebuild the archive

Place the original state directories from each of the six studies and `rim-arcs` under `STATES`. Use fresh archive and receipt destinations. The first audit compares the data with the records from the Spark. The second recovers the results from a new pass through the saved arrays.

```sh
job=scripts/workshop/pack_limits.py
python "$job" build --root "$STATES"
sha=$(shasum -a 256 artifacts/experiments/rim-limits/manifest.json | cut -d' ' -f1)
python "$job" audit --sha256 "$sha"
python "$job" audit --sha256 "$sha" --verify
```
