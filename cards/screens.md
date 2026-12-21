# AtomPile Gear Screens

Can you rank candidate gear mountings using inexpensive estimates? These tables give two views of the same atomistic parts. One summarizes contact forces at stationary poses. The other estimates motion by interpolating those fields. **Use both as inputs.** A completed estimate can fail the direct simulation. Neither table supplies direct grades or experimental measurements.

{{COUNTS}}

## Find the same position in both tables

All three configurations use a single split named `grid`. Read the `meshes` table to select the five training, two validation or three test gear pairs. Keep a whole gear pair in one partition, including all twenty operating conditions for a mounting. The same rotor can occur on different pairs. To measure generalization to new parts, reserve all pairs containing that part.

```python
from datasets import load_dataset

def table(name):
    return load_dataset("nicktitterton/atompile", name=name,
                        revision="screens", split="grid", streaming=True)

train = {m["mesh"] for m in table("meshes") if m["partition"] == "train"}
trial = next(t for t in table("estimates")
             if t["mesh"] in train and t["status"] == "completed")
keys = ["mesh", "span_angstrom", "axial_angstrom", "clock"]
mount = next(m for m in table("contacts") if all(m[k] == trial[k] for k in keys))
print([trial[k] for k in keys], trial["setting"], trial["nominal_load_pn_nm"])
print(trial["peak_reaction_nn"], trial["delivery_fraction"])
print([x / 1_000_000 for x in mount["millionths"][24:36]])
```

`mesh` gives driver then follower. Each `meshes` row records the source part identifiers, tooth counts, joint repeat length in tooth pitches and output inertia in eV ps². The four keys in the example give a nominal installation before perturbations. `span_angstrom` measures axis separation. `axial_angstrom` measures relative axial displacement. `clock` shifts the initial follower register by 0, 1 or 3 whole teeth.

## Contacts

The 25 spacings, 13 offsets and three registers give 975 positions per mesh. Divide `millionths` by one million. Reshape each list into five rows of twelve numbers. The rows correspond to errors of −0.24, −0.12, 0, +0.12 and +0.24 follower tooth. Read the columns in the order below. Each statistic spans one repeat, sampled twelve times per pitch.

1. Minimum and mean of the closest atom distance divided by contact diameter, capped at 1.5, then the fraction of poses below 0.68.
2. Mean and population standard deviation of interaction energy.
3. Mean and peak resultant force magnitude.
4. Mean and population standard deviation of signed output torque.
5. Root mean square torque along the ideal motion, largest absolute value and root mean square difference between adjacent values including wraparound.

Before computing statistics transform energy, force and torque using `x / (s + abs(x))` with scales 1 eV, 8 nN and 810 pN nm respectively. Torque along the ideal motion equals input torque minus output torque times the driver to follower tooth count ratio.

## Estimates

Only the 23 inner spacings and 11 inner axial offsets have a full menu. Each interior mounting has four signed nominal loads in pN nm and five settings. The sign selects the direction. The magnitude sets viscous resistance at ideal speed.

| Setting | Speed and load | Changes from nominal |
| --- | --- | --- |
| `nominal_18` or `nominal_54` | 18 or 54 ps per pitch | None |
| `near` | 36 ps per pitch, 1.35 times load | Spacing −0.19 Å, axial +0.71 Å, contact diameter +0.5% |
| `far` | 36 ps per pitch, 1.35 times load | Spacing +0.19 Å, axial −0.71 Å, contact diameter −0.5% |
| `reverse` | 36 ps per pitch, opposite direction | Start at rest with a half-pitch ramp |

The screen interpolates energy and its angular derivatives on the static field. It advances the follower at 512 steps per pitch. It clamps outlying spacings to the scan boundary and applies diameter shifts only to clearance. High estimated reaction forces can reject feasible designs, even without shifts. Always resimulate selected designs using atomic forces.

- `unseated` means no initial seat was found. All motion measurements are missing. `collision` indicates clearance below 0.62 contact diameters. `slipped` means departure from the tabulated phase range. `completed` means the estimated integration finished.
- The numeric columns give completion, initial and maximum absolute phase error in teeth, achieved to ideal speed ratio, peak support reaction in nN, minimum distance in contact diameters and relative energy imbalance. Values are rounded to six decimals. Partial paths describe only the accepted steps.
- `delivery_fraction` is present only for completed estimates. Divide viscous load work by positive drive work plus any net release of stored energy. This value is before applying the request's support limit and other admissibility tests.

## Sources and credit

Based on 8,307,000 stationary poses from the `gear_fields` table of AtomPile v1, manifest `{{PARENT}}`. The original thirty shard checksums, CAD identifiers, plans, operating conditions and processing receipts are in `provenance/`. See [static reductions](https://github.com/NTitterton/atompile/blob/main/docs/contact-fields.md) and [estimated motion](https://github.com/NTitterton/atompile/blob/main/docs/fast-turns.md) for reproduction and known errors.

Credit Nick Titterton, AtomPile Gear Screens, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain credit to Tom Moore for [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts) and the [MIT notice](provenance/Diamond_Machine_Parts.LICENSE).
