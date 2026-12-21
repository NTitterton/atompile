# AtomPile Moving Contacts

Would moving one hydrogen on a spinning gear lower its energy? Choose between staying still and moving 0.01 Å along a specified axis. Compare the energy changes given by two methods on the same 57-atom fragment and by a third method at eight preselected midpoints.

These are **diagnostic examples** from two related hydrogen sites on the same type of follower. They cover 14 assemblies in seven studies. Plans, temperatures, shaft motion and starting geometry vary. Consecutive frames are correlated. They do not define an independent training and test split.

{{COUNTS}}

## Inspect the first pair

```python
from datasets import load_dataset

def table(name):
    return load_dataset("./moving-contacts", name=name, split="diagnostic")

questions = table("questions")
pair = questions.filter(lambda r: r["geometry"] == 0)
print(pair[0]["prompt"])
for q in pair:
    print(q["method"], q["choice"], q["away_delta_ev"], q["toward_delta_ev"])

frame = table("fragments")[0]
print(frame["center"], frame["parent"], frame["bushing"])
print(frame["move_unit"])
```

Feed only `prompt` to a model. The choices are A for no change, B for moving away from the named bushing carbon and C for moving toward it. Ties favor the earlier option. The prompt describes the coordinates in the local frame to 0.0001 Å. It includes the method and every site, including the 25 boundary hydrogens. The recorded measurements use the original double-precision coordinates. Different coordinates can round to identical prompts. Group on `prompt_id` (SHA-256 of the UTF-8 text) and check `copies` and `conflicting` for duplicate inputs and multiple answers. Check actual energy differences when scoring nearly tied choices.

## Join the tables

1. `motion` holds the 5,008 observations. Its `frame` is a zero-based row in the parent’s `mobile_frames` configuration. The study, design, plan, stage and integration step identify the frame independently. Match a topology by study, design and pair digest. Time is in ps from the start of the indicated stage. The end of heating and the start of rotation can describe the same positions. The 64 initial frames at step zero have no checkpoint digest.
2. `fragments` has one row per distinct combination of contact ID and fragment coordinates. Join on `geometry`. Positions are in Å in the original axes. The `move_unit` vector points to the hydrogen from the bushing carbon, which need not be the closest carbon. Apply a shift only to the site given by `center`. The columns of `basis` are the local prompt axes. The `bond_index` pairs describe the starting connectivity used to cut the fragment.
3. Each `motion.native_index` maps the original 32 sites into the full moving machine. `native_cad_index` refers to the source part named by its topology. Each pair in `cut_index` gives the retained and removed endpoints of an original edge. Place a cap 1.095 Å from the retained site toward the removed one. All indices start at zero. The 32 full-machine forces in `machine_forces_ev_a` are in eV/Å.
4. `measurements` joins by `geometry`, `method` and `choice`. The signed displacement is in Å, the energy in eV and the force array in eV/Å. Positive `projected_ev_a` points away from the bushing. Use the `status` field before using an energy. The additional ±0.00001 Å probes check forces at the driven midpoints. Energy-only calculations have empty force fields. `extra_json` holds solver details or a failure record.
5. `questions` contains one example per geometry and method with three successful energy calculations. The two deltas subtract the energy of staying still. The stored `choice` and `answer` select the lowest energy. Compare energy differences only within a geometry and method. Absolute energy zeros differ across methods.

## Measurement and limits

The trajectories come from AIREBO simulations of the full hydrocarbon gears. The two principal comparisons use AIREBO and GFN2-xTB on the **same capped fragments**. The eight RKS PBE-D3(BJ)/def2-SVP checks use the same geometries from the same trajectories. Consult the [settings](provenance/solvers.json) and [protocol](provenance/study.json) for the scope and provenance of the calculations. Only the starting positions have PBE force calculations. The two cheaper methods have forces at all three choices.

The [analysis](provenance/summary.json) uses both contacts after the start of driven motion in the two warm plans. Filter `motion.primary` before joining the measurements to recover that population. Repeated observations can refer to one calculation. The outcome measures the immediate energy of a frozen fragment after a move. It does not establish the stability, losses or lifetime of an operating gear. The [cross-host check](provenance/replication.json) compares the same classical calculation on two computers.

The parts derive from Tom Moore’s Diamond Machine Parts. Keep the [license and attribution](provenance/Diamond_Machine_Parts.LICENSE) with these files. This is a private research build.

| Input | SHA-256 |
| --- | --- |
| AtomPile parent manifest | `{{PARENT}}` |
| Motion input manifest | `{{INPUTS}}` |
