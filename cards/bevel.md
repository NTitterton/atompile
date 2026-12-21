# AtomPile Bevel

Can an eight-tooth gear turn a second one around a corner? This collection includes a 10,092-atom drawing, the interactions with its nanotube bearings and two simulation studies. In one, an ideal motor sets the speed. In the other, a finite torque turns a free input shaft. Both drive a free output against a viscous load.

{{COUNTS}}

## Train on the bearing game

Each row in `bearings/train` describes a signed launch. Choose one of 2,592 builds. An adversary can concentrate half the probability on any two of the six installations. Use both directions on the same installation and give failed launches zero credit. The game rewards 75% of the worse direction plus 25% of the mean.

```python
import numpy as np
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "bearings", revision="bevel", split="train")
credit = np.full((2592, 6, 2), np.nan)
for r in rows:
    address = r["index"], r["case"], int(r["trial"]["load"] < 0)
    assert np.isnan(credit[address])
    credit[address] = r["credit"]
assert np.isfinite(credit).all()
paired = 0.75 * credit.min(axis=2) + 0.25 * credit.mean(axis=2)
worst = 0.5 * paired.mean(axis=1) + 0.5 * np.sort(paired, axis=1)[:, :2].mean(axis=1)
print("Best fixed build on training cases", worst.round(12).argmax())
```

**Keep rows with the same `path_id` together.** One integration can score 32 angles of the stationary input tube. Recompute the tube interaction, guide forces and drive work at each angle. Two distinct builds can also arrive at the identical installed position. The 31,104 training scores cover 28,800 different installed launches and 900 distinct path settings. Repetitions are useful for evaluating a decision under uncertainty. They would inflate the effective sample size if counted as independent trials.

The fixed [design game](https://github.com/NTitterton/atompile/blob/main/docs/bevel.md) uses validation cases to compare a shortlist. Test cases cover only the selection and specified controls. Validation and test cannot score an arbitrary new build without simulation. The `diagnostic` examples informed development and may share settings with training. Keep all results for a test installation together, including both directions, resolutions, cold starts and three-turn extensions. Installation numbers are local to each study. Reuse the corresponding first eight test numbers in the extra panels.

## Read the measurements

- `designs` maps the zero-based `index` to a nominal design. The as-drawn diagnostic uses −1. Each launch stores its realized `design` including the installation error. Outward adjustments and lateral offset are in Å. Tube angles use turns. Relative phase and the starting position use teeth, with eight teeth per turn.
- `trial` stores time per pitch in ps, signed nominal load in pN nm, step limit in ps, number of pitches, starting position and whether the drive starts at rest. `dt_ps` is the actual step. `ratio` measures output displacement divided by input displacement. `phase_teeth` is the maximum absolute tracking error. `r_over_sigma` measures the closest gear contact in units of the pair contact diameter.
- `passed` requires completion and an empty `violations` list. Inspect the [limits](provenance/bevel.json) before interpreting a completed run. `peak_nn` reports the gear mesh, shaft and guide force peaks in nN. The input is a and the output b. Reported work and stored energies use eV. `delivery` divides load work by positive motor work plus any drop in stored energy. A failed or stalled run may still have a high work fraction. Only admissible delivery contributes to `credit`.
- `motors` uses build 1280 and [bounded controls](provenance/bevel-motor.json) on a separate set of installations. Only the exploratory examples use the nominal setting. Both gears are free. The criteria also require the requested angular travel and mean rates over the second half. An interrupted launch has no second-half speed measurement. The `first_turn` hash checks continuity with longer trials. These tables contain summaries, without intermediate trajectories.

## Compare the installations under limited torque

`transfer` adds 512 launches of three other assemblies. Use the same [control laws and installation errors](provenance/bevel-transfer.json) as the 192 relevant reference launches from `motors`. The two tables have identical fields. For each split, group by `case`, `controller` and signed `trial.load`. The main comparison uses the `test` split and controller `feedback`. Compare the fraction of cases passing in both directions for build 1858 and reference 1280. The fixed command, training mean leader and input tube at zero rotation provide controls. The `cold` and `duration` splits compare only these two main designs using feedback.

Changing the input tube can affect the trajectory when the input is free. For this reason `path_id` includes that tube angle and the controller in both torque tables. This experiment uses the same cases as the motor comparison. Do not count them twice when estimating uncertainty.

## Recover the drawing

`sites` preserves atom order, atomic number, coordinates in Å and the two original selection flags. `bonds` uses zero-based site numbers. The codes 1 and 3 represent the source labels `bond1` and `bondg`. Use the axes and centers in the [geometry checks](provenance/bevel-checks.json). The [reader](https://github.com/NTitterton/atompile/blob/main/src/nanollm/bevel/data.py) reconstructs any launch pose directly from the tables. `supports` has 4,096 angular samples per shaft including energy and torque in eV, force in eV/Å and the closest gap in Å and contact diameters.

The two studies concern **one** hydrocarbon drawing with rigid components, approximate nonbonded interactions and idealized constraints. They give no evidence of thermal lifetime, ease of fabrication or performance on a new molecule.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), file `spur gears/90_deg_spur_gear_sing_sup.mmp`, SHA-256 `{{SOURCE}}`. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Simulation records](provenance/sources.json) · [Source catalog](provenance/catalog.json) · [Objects](provenance/objects.csv)
