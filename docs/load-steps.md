# What if we approach the load in steps?

Removing [chain 15 from Move 42](four-cuts.md#did-any-nominated-wheel-qualify) leaves a pair that weighs 122,196.375 Da. Seven signed loads passed. The positive 3–7 load reached a point where the minimizer found bad local curvature. The forces were still too large to interpret the twist. A different wheel stopped on a displacement or coordinate check.

These observations motivated this [follow-up](../configs/load-steps.json). The original Four Cuts scores stay fixed. We ask whether the same physical test can be completed by changing how we approach the load.

## Which wheels?

| Follower | Why include it? |
| --- | --- |
| Move 42 | All eight static signs passed after one jump to full load. |
| Chain 15 removed | **Primary.** Does the 3–7 positive load resolve without losing another pass? |
| Chains 9, 10, 15 and 19 removed | The self-play choice returned after every load and missed both 2–6 twist limits. |
| Chains 4, 7, 14 and 15 removed | The base model’s 2–6 positive load stopped before release. |

This is a deliberate selection from known outcomes. Passing on chain 15 would still miss the mass goal by 196.375 Da. A different loading path can also lead to a different local minimum.

## Two schedules

Begin from the same relaxed, unloaded drawing for every sign. Fix the hub, force directions, sector shares, potential and convergence checks as in [Four Cuts](four-cuts.md#repeat-the-signed-tests). Start each minimization from the previous endpoint. Apply the sign to every torque in the schedule.

* **Two steps** use 535 and 1,070 pN nm.
* **Five steps** use 215, 430, 640, 855 and 1,070 pN nm, rounding the intervening levels to the nearest five.

We require a resolved, undamaged state after each increment. An unresolved, damaged or stopped point ends that attempt. Keep the sign in the score. At full load measure the twist relative to the original unloaded drawing. Apply the 20 to 40 millidegree band only there. Release directly to zero, then check the displacement of every atom and the energy relative to the same original state. The recorded work at full load is the final force pattern dotted with the total displacement. It is not an integral along the loading path.

The primary wheel must pass all eight signs under both schedules. Compare each gear with its single-jump measurements. Keep missing results visible. A repeat reverses the order of gears, schedules, diameters and signs, preserving the increasing load within each attempt. Compare the state digests and grades. These are static calculations. They say nothing about the time a real motor would need to reach that torque.

## Repeat the calculation

From the project root use the [same LAMMPS library](bevel-flex.md#reproduce-the-comparison) as the original study. Set `LIBRARY` to the shared library and `WORK` to a fresh working directory. These commands use two CPU workers.

```sh
step=scripts/workshop/load_steps.py
python "$step" inputs
python "$step" control --root "$WORK-check" --library "$LIBRARY"
for mode in measure repeat verify
do
    python "$step" "$mode" --root "$WORK" --library "$LIBRARY" --workers 2
done
python "$step" check
```

For a new study run `record` just before `verify`. With both published files `check` needs no new force solves. The [runner](../scripts/workshop/load_steps.py) checks the original single-step force records and reproduces the exact unloaded state for every new path. The [independent scorer](../src/atompile/load_steps.py) checks that the reference stays fixed, that every increment was attempted in order until a stop, and that no second measurement was substituted for a missing release.

Before running either schedule we repeated the **one-step** 3–7 positive load for Move 42 and chain 15, then the 2–6 positive load for the two four-cut wheels. All four records matched, including the unsolved 3–7 and the stopped 2–6.
