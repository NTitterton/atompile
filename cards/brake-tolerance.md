# AtomPile Brake Tolerance

**Work in progress.** Which gear keeps working if the brake setting changes? Compare eight 16-tooth carbon gears on the same shafts at the same mass. The driver, placement and all 128 initial conditions are matched. Each pair weighs 115,570.736 Da and contains 13,880 atoms.

[Study and replay](https://github.com/NTitterton/atompile/blob/main/docs/cold-loads.md#replay-all-eight-wheels) · [First six wheels](provenance/rules-cut-loads.json) · [Two additional wheels](provenance/rules-cold-loads.json) · [Service conditions](provenance/rules-five-loads.json)

Cold led at 925 pN nm with 120 passes in 128 starts. Uniform led across all five brakes with 81 starts, against 78 for Cold. The 10,240 trajectories all reached the end of the scheduled interval. Only 8,559 met all pass conditions. The two step sizes disagreed on 195 of the 5,120 matched trials.

## Compare two designs

```python
from datasets import load_dataset

rows = list(load_dataset(
    "nicktitterton/atompile", "coverage", revision="brake-tolerance",
    split="results", streaming=True,
))
for wheel in ["cold", "uniform"]:
    panel = [r for r in rows if r["role"] == wheel]
    print(wheel, sum(r["nominal"] for r in panel), sum(r["all_five"] for r in panel))
```

Each row in `coverage` follows one start through ten direct simulations. Low bit first, the five bits correspond to 650, 787.5, 925, 1,062.5 and 1,200 pN nm at the target speed. Actual drag varies with speed. `at_5fs` and `at_1p25fs` record the two time steps. `together` is their intersection. Value 31 means the start passed all ten trials. `split_count` counts the settings where the two steps disagree.

{{COUNTS}}

## Follow an individual launch

Use `drawing`, `start`, `brake_pN_nm` and `step_fs` as the key in `launches`. Start 63 is reverse from rest at opening 7 with torque control. Try the wheel named `cold` at 650 and at 925. The name refers to the search objective. It is distinct from the initial speed of each trial.

- Each `record` is the full JSON summary returned by the simulator. The `status` field says whether integration finished. `passed` checks both motion and the 80 eV supply limit. Several limits can fail on the same launch.
- `work_eV` is brake work, `uniform_eV` its uniform-speed contribution and `supply_eV` the charged input. Read those numbers alongside `passed`. A failed trajectory can transfer energy. `clearance` is the minimum distance divided by the pair’s contact diameter. `peak_support_nN` is the peak support reaction. `late_speed` is a dimensionless fraction of the target under torque control.
- `rotors` and `cuts` reconstruct the reference atoms and connectivity. `wheels` gives the eight drawings, moments of inertia in Da Å² and signatures. `starts` defines the opening, drive and initial state. `plans` includes results. The [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/brake_tolerance.py) can regrade a complete copy on CPU.

The same control can appear in several studies. Here each launch appears once. These closely related drawings were selected after searches. Treat them as one family when separating training from evaluation. These are rigid gear simulations with atom-pair contacts. They do not establish flexible response, the loads between samples, fabrication or service life.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). New cuts at the teeth and core include added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
