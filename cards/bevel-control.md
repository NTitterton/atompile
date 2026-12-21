# AtomPile Bevel Control

Choose the positions of two shafts and the feedback law of a small motor. Can one fixed choice drive a pair of right-angle hydrocarbon gears in **both directions, from rest and at speed**, when the motor can apply at most twice the nominal load? This is a measured game in a rigid simulation with 10,092 sites. It is a [follow-up to the fixed-speed bearing study](https://github.com/NTitterton/atompile/blob/main/docs/bevel-control.md).

{{COUNTS}}

## Train a player

In `launches/train` every combination of 81 programs, 16 installations, two starts and two directions appears exactly once. Give each launch its work fraction after the mechanical and speed checks. A failure earns zero. One installation earns 75% of the lowest credit and 25% of the mean across its four launches.

```python
from itertools import combinations
import numpy as np
from datasets import load_dataset

raw = load_dataset("nicktitterton/atompile", "launches", revision="bevel-control", split="train")
x = np.full((81, 16, 4), np.nan)
for row in raw:
    q = row["trial"]
    key = row["index"], row["case"], 2 * int(q["cold"]) + int(q["load"] < 0)
    assert np.isnan(x[key])
    x[key] = row["credit"]
assert np.isfinite(x).all()
utility = 0.75 * x.min(axis=2) + 0.25 * x.mean(axis=2)
pairs = np.array(list(combinations(range(16), 2)))
game = 0.25 * utility.mean(axis=1, keepdims=True) + 0.75 * utility[:, pairs].mean(axis=2)
print(game.shape, game.min(axis=1).argmax())
```

The designer chooses a row. The tester chooses a column and earns the negative of the designer's score. Each column places one quarter of the probability evenly over all 16 installations and the rest evenly over one pair. The last line gives a fixed worst-case baseline. [Play a single hidden draw in PettingZoo or train both sides](https://github.com/NTitterton/atompile/blob/main/docs/bevel-control.md#play-a-training-round).

The validation split includes only shortlisted programs. The test split includes the two selected programs and specific controls, which can overlap. Program 81 is a **3× comparison only**. The `repeat` and `duration` splits reuse the first eight test installations. Keep these rows with their test case, never in a training or selection set. A repeated case number across train, validation and test denotes different installations. Only the training split supports arbitrary choices from the 81 programs. The other splits cannot support unbiased evaluation of a different arbitrary policy.

## Understand a measurement

* `programs` gives the nominal placement and controller. `installations` gives three mounting errors in Å, phase and starting position in teeth, time per pitch in ps and the unsigned nominal load in pN nm. Use `test` installations for repeat and duration. The `index` field is local to this dataset. It is a motor program, distinct from a bearing index in the Bevel dataset.
* A `launches` row includes the realized `design` and signed `trial`. Angles of the stationary tubes are in turns. The follower sees a viscous load. The multiplier on signed load is the feedback bias plus the gain times fractional speed error, clamped between zero and the limit. The input gear has no added inertia. Cold launches ramp target speed over one tooth period and get an extra half period to travel the requested distance.
* Work and changes of stored energy are in eV. `delivery` divides viscous load work by positive motor work plus any net depletion of stored energy. `violations` lists all failed [contact checks](provenance/bevel.json) and [motor checks](provenance/bevel-motor.json). The `late_input` and `late_output` fields give signed mean speeds relative to the target in the second half of completed runs. An interrupted run has null late speeds. Peak forces are in nN. `phase_teeth` is maximum tracking error. `ratio` compares output and input travel. `r_over_sigma` measures clearance in pair contact diameters.
* `first_turn` hashes the first eight pitch periods or the available trajectory through early termination. `endpoint` includes the extra half period on a cold start. Both keep the final state and omit its next command. Use `path_id` to identify repeats of the same physical inputs.
* `sites` and `bonds` preserve the original drawing and its indices. `supports` gives the periodic nonbonded interactions inside the nanotube bearings. [Reconstruct positions](https://github.com/NTitterton/atompile/blob/main/src/nanollm/bevel/data.py) from the atom table, [axes and centers](provenance/bevel-checks.json) and the realized program.

These are approximate rigid-body calculations with ideal supports. They omit flexure, thermal motion, electrical losses and actuator implementation. The measured launch count does not represent independent molecules. The entire experiment starts from one drawing. [Experiment plan](provenance/bevel-control.json) · [Solver receipts](provenance/sources.json) · [Analysis](provenance/outcomes.json)

Derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), file `spur gears/90_deg_spur_gear_sing_sup.mmp`, SHA-256 `{{SOURCE}}`. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Source catalog](provenance/catalog.json) · [Objects](provenance/objects.csv)
