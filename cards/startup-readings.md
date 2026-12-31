# AtomPile Startup Readings

**Research edition, work in progress.** Choose a motor command from what you know at the current instant. Then check the actual motion, work and forces. Three wheels, 32 starts per wheel, two integration steps and 16 control laws give **3,072 matched trials**. A separate nine-run calibration on Cut 33 includes the history used to make the fixed schedules.

[Read the experiment](https://github.com/NTitterton/atompile/blob/main/docs/sparse-feedback.md) · [Python reader and simulator](https://github.com/NTitterton/atompile/blob/main/docs/sparse-feedback.md#follow-a-command-from-speed-to-work) · [Controller rules](provenance/rules-sparse-feedback.json) · [Original launch report](provenance/startup-feedback.json) · [Paired report](provenance/sparse-feedback.json)

The six paired readings gave Move 42 **28 of 32 starts** at both time steps. A time-only schedule recorded on a different gear gave 29. Of the intervals tried, 2 and 3 ps preserved all 96 starts across the three wheels. One-picosecond updates missed the second-half travel limit on a reverse start at opening 7. These are matched rigid-body simulations with exact readings and no sensing delay unless specified.

## Read the six updates

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "readings",
                    revision="startup-readings", split="practice", streaming=True)
run = next(x for x in rows if x["profile"] == "every12")
for i in range(24, min(168, len(run["gain"])), 24):
    u, v = run["driver_ratio"][i], run["follower_ratio"][i]
    measured = run["gain"][i] / 1.5
    assert abs(measured - min(1, max(0, 1 + v - u))) < 1e-12
    print(i / 2, measured * run["motor_pN_nm"])
```

The printed values are time in ps and the next signed torque in pN nm. The controller starts at full torque from rest. It reads both speeds every 12 ps until the motor returns to full torque at 84 ps. The viscous brake is rated at 1,070 pN nm. Its actual load depends on the speed. The gears stay rigid throughout each 672 ps drive.

{{COUNTS}}

## What to join

- Join `starts` to either `launches` or `readings` using **split and start**. Join the latter two on **split and id**. IDs restart in each split. The key `trace_sha256` refers to the full integration trace, which can be identical under different control rules.
- `starts` has the axes, indexing, sign and initial conditions. The extra settings in `settings_json` include the drag coefficient, target speed and inertias. `launches` gives each outcome, peak shaft reaction in nN, energy in eV, time in ps, impulse magnitude in pN nm ps and which limits failed. The peak phase is in tooth pitches. `gap_ratio` is the smallest separation divided by its contact diameter. `metrics_json` preserves the endpoint and all remaining scalar checks.
- `readings` records five aligned lists. Driver and follower speeds are fractions of their respective signed targets. Multiply `gain / 1.5` by the signed motor rating. Forward and backward travel are nonnegative angles in radians relative to the requested driver direction. Each entry covers half a ps during startup. One final entry includes all motion from 84 ps to termination. A stop can truncate a block.
- `rotors` includes the eight-tooth driver and four followers with local atom coordinates in Å, atomic numbers and zero-based bonds. The names `both-33`, `both-34-042`, `free-92` and `ring-94` identify Cut 33, Move 42, Free 92 and Ring 94. `plans` contains protocol and report JSON. `reference` gives the original 128 grades per wheel at each integration step, 32 of which are replaced for each controller in the published grade.

## Avoid giving a model future information

The travel and command columns are labels. The speed samples between updates are audit measurements. Hide them from a controller with a longer period. With `driver12` hide the output speed too. With `delayed12` use the speeds at the previous boundary, including the known zero speeds for the first update. Fixed schedules need neither speed. The reader exposes a `decisions` iterator that enforces those input choices. Split by wheel before fitting and keep repeated starts and time steps together. These are public trials on familiar shapes. They omit deformation, thermal noise, measurement error and wear.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). The interior edits create new surfaces and hydrogen terminations. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
