# AtomPile Bevel Restart

What could change in the next **10 femtoseconds** if another force model took over during a reversal? Follow two starts of the same right-angle gears. Either continue with AIREBO or move all 10,092 sites subject to the original constraints using the mean forces of four [AIMNet2 models](https://huggingface.co/isayevlab/aimnet2-wb97m-d3/tree/9f251a1400101048e2a71f4d28e3c5116bde18eb). Both starts come from program 59 in [Bevel Launch](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-launch) at 1 ps, just after the motor chose its maximum torque.

**This is an extrapolation test.** There are 6,640 carbons here. The [AIMNet2 authors](https://github.com/isayevlab/aimnetcentral/blob/main/docs/models/aimnet2.md#limitations) describe testing on molecules up to about 100 heavy atoms. This abrupt switch can release strain. The short traces cannot measure operating efficiency or establish which motion is correct.

**Use the neural trajectories only as failure diagnostics.** The four-model mean can include extreme individual predictions even when the total charge is small. To exclude these trajectories from a training set, omit `members` entirely and keep rows in `steps` and `frames` only when the corresponding `runs.method` is `airebo`. Those four continuations serve as a simulation reference. All eight branches share two starting geometries. The label `train` in the file layout gives the location of the tables.

The [work and site report](provenance/bevel-restart-work.json) labels each run with `use` set to `extrapolation_diagnostic` or `reference_continuation`. The listed force and charge maxima are individual predictions on the trajectory of the mean. Indices of ensemble members and atoms start at zero.

Across both directions and both timesteps, member 2 predicted a peak charge of +21.14 to +22.08 e on carbon 8811. Absolute site charges from all other members stayed below 0.93 e. The mean field produced final energy residuals of −23.022 and +1.755 eV at the finer step, compared with less than 3 × 10⁻⁹ eV in magnitude in the AIREBO continuations. See the [comparison of all eight trajectories](https://github.com/NTitterton/atompile/blob/main/docs/bevel-launch.md#what-happened-after-the-switch).

{{COUNTS}}

## Read the rates at the two ends of the interval

```python
from datasets import load_dataset

def rows(table):
    return load_dataset("nicktitterton/atompile", table,
                        revision="bevel-restart", split="train", streaming=True)

runs = {r["run"]: r for r in rows("runs")}
for sample in rows("steps"):
    key = sample["run"]
    if sample["step"] in (0, runs[key]["samples"] - 1):
        print(key, sample["time_ps"], sample["drive_rad_ps"], sample["drive_rim_rad_ps"])
```

- `runs` crosses load sign, force field and integration step of 0.1 or 0.05 fs. The two source trajectories each supply four restarts. All times in `steps` and `frames` are elapsed from the switch, in ps. The 10 fs window covers 2% of a single motor interval.
- `steps` records both angular positions in radians and rates in rad/ps, including the initial sample. Torques are in eV per radian. Net and positive input work, dissipation, energy residual and potential and kinetic energies are in eV. Energy references differ by force model. `mesh_nn` measures the net force on the output shaft, gear and bearing in nN.
- `frames` stores every position in Å, every velocity in Å/ps, the active energy and the forces in eV/Å as used by the integrator. Forces here include interactions at fixed sites. External torque and constraint reactions are separate. Use `run` and `step` to join `steps`. Reshape site vectors to (10092, 3) in `sites` order. `bonds` describes the source drawing.
- `members` gives four rows per neural frame and none per classical frame. Each has an energy, a partial charge in elementary charges per site and the Cartesian forces. Join on `run` and `step`, checking `frame_sha256` against `frames.sha256`. The neural trajectory uses the mean calculated in float64. Each member evaluates these same coordinates.
- `starts` contains the reference positions for shaft rotation (`origin`), the switch state (`x`, `v`, `f`) and the original 101 time samples in the [launch column order](https://github.com/NTitterton/atompile/blob/main/src/nanollm/bevel/launch.py). All rows share one drawing and closely related histories. Keep this single train split together for model development.

[Protocol](provenance/bevel-restart-plan.json) · [Numerical checks](provenance/bevel-force-precision.json) · [Measurements](provenance/bevel-restart.json) · [Replay](https://github.com/NTitterton/atompile/blob/main/docs/bevel-launch.md#repeat-the-switch)

Derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), file `spur gears/90_deg_spur_gear_sing_sup.mmp`, SHA-256 `{{SOURCE}}`. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Source catalog](provenance/catalog.json) · [Objects](provenance/objects.csv)
