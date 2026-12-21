# AtomPile Cold Starts

Choose one 198,230-site gear assembly that can start either way, with the same placement and no adjustment between directions. Two simulation studies investigate [turning the upper track over](https://github.com/NTitterton/atompile/blob/main/docs/bidirectional.md) and [rotating only the upper output by whole teeth](https://github.com/NTitterton/atompile/blob/main/docs/tooth-index.md). All four active gears and the passive flywheel are rigid. A sliding shaft, spring, damper, viscous load and speed-dependent motor are ideal elements. No temperature or wear model is included.

{{COUNTS}}

## Try the design game

Read just `pairs/train`. Each row contains two launches from rest on the same contact. A failure in either direction makes the lower credited delivery `floor` zero. In training the reward `utility` gives 75% weight to that lower value and 25% to the mean. The tester puts half the probability on three installations. The other half is uniform over all nine.

```python
from itertools import combinations
import numpy as np
from datasets import load_dataset

train = load_dataset("nicktitterton/atompile", "pairs", revision="cold-starts", split="train")
m = np.full((31, 9), np.nan)
for r in train:
    if r["arm"] == "index" and r["register"] > 0:
        i = r["register"] - 1
        assert np.isnan(m[i, r["case"]])
        m[i, r["case"]] = r["utility"]
assert np.isfinite(m).all()
triples = list(combinations(range(9), 3))
payout = 0.5 * (m.mean(axis=1, keepdims=True) + m[:, triples].mean(axis=2))
print(payout.shape, 1 + payout.min(axis=1).argmax())  # (31, 84) and register 9
```

The two other games use `arm` parallel and opposed, each with 81 builds and the same 84 triples. Index zero is the original control. The three games use separate strategy distributions. See the [solver and two-player environment](https://github.com/NTitterton/atompile/blob/main/docs/bidirectional.md#play-from-the-paired-launches).

## Keep the related trials together

* The 1,746 training rows describe **1,737 distinct pairs**. Nine control pairs occur in both studies, with identical deliveries and command hashes. They also use the cold free-seat starts at 10 fs in [Governor](https://huggingface.co/datasets/nicktitterton/atompile/tree/governor). Use `pair_id` to deduplicate. Use `study` and `pair_id` together to join the two configurations.
* `installation` hashes the starting tooth, radial and axial errors in Å and contact diameter multiplier. `case` is local to the study and schedule. Both validations reuse the nominal installation from training at 5 fs and add 16 fresh draws each. The test split at 5 fs uses 32 new installations **per study**. Compare builds within study.
* `repeat` repeats the test at 2.5 fs. `duration` and `duration_repeat` extend selected test runs from 32 to 96 pitches at the two respective step sizes. Keep these with their test installations. Validation and test contain only selected designs and controls. Use fresh simulations to evaluate any other selection.

## What is in a row?

`build` hashes both the upper orientation and five design variables. These are the shaft separation and track height in Å, the stagger and parked offset in tooth pitches, and the additional whole-tooth register of the upper output. `pair_id` adds installation, duration and time step. `starts` gives both signs as separate records. Each pitch is 150 ps, with nominal load ±1,620 pN nm. The shafts start without spin, spring displacement or translation speed. A signed command starts a fresh launch. There is no mid-run reversal.

`credit` is the load work divided by positive motor work plus any net draw on stored energy, with zero for a failed launch. `delivery_fraction` retains the raw ratio where defined. Work is in eV, reaction in nN, phase tracking error in teeth, shaft motion in turns and clearance in pair diameters. A short run can fail several limits. The field `peak_at_output_pitch` is available for the index study. `record_json` preserves the original trial including controller, energy accounting and any interval peaks for exact replay of the analysis.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). [Original notice](provenance/Diamond_Machine_Parts.LICENSE) · [Source index](provenance/catalog.json) · [Inputs](provenance/objects.csv) · [Solver records](provenance/sources.json) · [Mounting protocol](provenance/bidirectional.json) · [Register protocol](provenance/tooth-index.json). The [v1 rotor tables](https://github.com/NTitterton/atompile/blob/main/RELEASE.md#download-selected-tables) supply the starting atom coordinates from manifest `{{PARENT}}`.
