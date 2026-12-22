# AtomPile Edited Fields

What changes when you remove the same row of atoms from every tooth? Compare the original eight-tooth driver and 16-tooth follower with 14 edits. The release includes 137,592,000 stationary poses with energy, force, torque and clearance. The predictions of how the gears might move are in a separate table.

{{COUNTS}}

## Read one pose

```python
from datasets import load_dataset

data = load_dataset(
    "nicktitterton/atompile", "fields", revision="edited-fields", split="train", streaming=True
)
pose = next(iter(data))
print(pose["span_angstrom"], pose["axial_angstrom"], pose["r_over_sigma"])
residual_ev = pose["drive_ev"] + pose["output_ev"] + pose["span_angstrom"] * pose["fy_ev_a"]
print("Axial moment residual in eV", residual_ev)
```

### Splits for predicting contact on a different cut

Keep all poses of one pair together. Randomly splitting neighboring points would give a model near duplicates at test time. Program 0 is intact, 1–7 are [suggestions from an assembly model](https://github.com/NTitterton/atompile/blob/main/docs/joint-design.md) and 8–14 are seeded controls. Each control changes the same gear as its paired suggestion. Two controls, programs 8 and 12, form the validation set. The other five controls form the test set. `programs`, `sites` and `bonds` are shared reference tables containing all drawings under `train`. The `field_split` column in `programs` says where to find the corresponding measurements.

These splits measure transfer to other cuts of the **same two original rotors**. All pairs have one component in common with the intact pair. Separate machine design experiments allow all 15 stationary fields as input and hold out entire installation requests. If your goal is contact prediction, keep the corresponding `estimates` and downstream simulations out of training too.

### Reassemble a pair

Join `programs` to `sites` and `bonds` on gear and cut number. S8 uses `driver_cut` and H16 uses `follower_cut`. Coordinates are in Å about each shaft. Bonds use zero-based indices within the edited part. Retained atoms give their index in the original part. New hydrogen caps give the original indices of the bonded carbon and the atom it once faced. The [edits](https://github.com/NTitterton/atompile/blob/main/src/nanollm/gears/carve.py) preserve the reference axes. The caps are placed at 1.095 Å without subsequent relaxation.

Rotate each part about its z axis. Let `q = input_teeth` and `e = tracking_teeth`. Use angles in radians.

- Turn S8 by `2π q / 8`.
- Turn H16 by `π + 2π (0.5 − q + clock + e) / 16`. Translate by `(span_angstrom, 0, axial_angstrom)` after rotation.

Each Parquet shard contains one program and one starting index (0, 1 or 3). Each row group is one shaft spacing. Within a group, `axial_angstrom` varies slowest, then `input_teeth`, then `tracking_teeth`. The complete grid has 25 spacings × 13 axial displacements × 192 input angles × 49 tracking errors per shard. The [reader](https://github.com/NTitterton/atompile/blob/main/src/nanollm/gears/edited_fields.py) reconstructs both rotors from these tables.

### Interpret the interaction

`energy_ev` is the cross-gear interaction in eV. `fx_ev_a`, `fy_ev_a` and `fz_ev_a` are the net force on the follower in eV/Å. `drive_ev` and `output_ev` are signed torques about the two z axes in eV. `distance_a` and `r_over_sigma` are separate minima over interacting pairs, one in Å and the other in contact diameters. The closest pair in one metric can differ from that in the other. A value of 1,000 indicates an empty contact list.

This is a [rigid, nonreactive Lennard-Jones screen](https://github.com/NTitterton/atompile/blob/main/src/nanollm/gears/contact.c). Interactions fade from 2.16 to 3 diameters. Below 0.5 Å the energy and the radial force coefficient use a distance floor. The two distance channels retain true distances. The table includes severe collisions and numerical extremes. Exclude these before fitting an equilibrium force model. There are no intramolecular forces or thermal motion. Values are float32. The angular coordinates and drawing positions are float64.

### Screen a possible motion

`estimates` predicts an approximate response over 16 pitches with a motor at prescribed speed and a viscous load. It covers interior mountings, four signed loads and [five settings](provenance/robust.json), including two choices for nominal speed. Positions and loads are nominal before offsets. The simulation uses interpolated stationary fields and 512 integration steps per pitch. Status records an unseated start, collision, slip or completion. An unseated start has missing readings. Even a completed run may exceed a design limit. Compare these [approximations](https://github.com/NTitterton/atompile/blob/main/docs/fast-turns.md) with direct measurements before judging an installation.

For program 0 the raw fields are a fresh measurement. The motion forecasts retain the original AtomPile v1 values for comparison with earlier policies. The [paired audit](provenance/joint-stock.json) records both readings at every float32 address that changed. The remaining 14 programs use the raw measurements here. [Scan record](provenance/joint-scans.json) · [Forecast record](provenance/joint-forecasts.json) · [Planned comparisons](provenance/joint-design.json) · [Edit menu](provenance/joint-menu.json)

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), files `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). Preserve the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Objects](provenance/objects.csv)
