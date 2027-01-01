# AtomPile Shaft Trials

**Work in progress.** Which lightened gear can keep turning when the motor and the brake stay the same? Test four hydrocarbon transmissions at 39 placements per drawing, then drive the selected pairs for three consecutive intervals. All measurements are rigid contact simulations.

[Methods and Python replay](https://github.com/NTitterton/atompile/blob/main/docs/common-drive.md#reuse-the-matched-starts) · [Protocol](provenance/rules-common-drive.json) · [Mounting choices](provenance/common-drive-mounts.json) · [Measured results](provenance/common-drive.json)

At its chosen placement the irregular Move 42 wheel delivered 0.31246 eV per kDa on 16 reserved starts, 4.42% more than Ring 94. Ring 94 delivered slightly more brake work per interval and passed 95 of 96 starts across three spacings. Move 42 passed 92. Each score includes both integration steps and assigns zero to a failed start.

## Read a confirmation result

```python
from datasets import load_dataset

repo = "nicktitterton/atompile"
def read(name):
    return load_dataset(repo, name, revision="shaft-trials",
                        split="confirmation", streaming=True)

starts = {s["id"]: s for s in read("starts")}
for row in read("matched"):
    if row["primary"]:
        s = starts[row["fine_id"]]
        print(s["drawing"], s["span_A"], s["axial_A"],
              s["position"], s["direction"], row["passed"], row["credit_eV"])
```

The paired credit is the lower mean brake work per 672 ps interval in eV. A single failure at either step size gives zero. The primary rows cover 16 starts per wheel at odd positions and the selected seating. To obtain work per mass for one wheel, average its 16 credits including zeros and divide by the **pair** mass in kDa. In the report, divide `mass_mDa` by 1,000,000 to get kDa. The brake's actual torque depends on speed. The nominal 1,070 pN nm is its rating at the target speed.

{{COUNTS}}

## How to use the data

* `rotors` contains the common driver and four followers. Read atomic numbers, rotor-local positions in Å and zero-based bonds. `intact` is the original H16. `shims` has trimmed teeth. `ring-94` and `both-34-042` add regular and irregular interior cuts respectively. `plans` contains the study rules, both reports and file hashes.
* Join `starts`, `trials` and `signals` by split and `id`. Each `intervals` row also has a one-based window number. Requested starts contain the shaft spacing, axial offset, register, tooth position, motor sign, integration grid and command rule. Launch outcomes include the seating record, first missed interval, failures, credited work and trajectory summary. Intervals with `measured=False` were never integrated. A measured interval can fail even when the integration finished. Inspect the trial for setup or supply faults.
* `signals` includes signed speed ratios, controller gains and subsequent positive and backward travel in radians. Before 84 ps each sample covers up to 0.5 ps. A final entry, when present after 168 samples, covers the remainder of the first interval. Feedback reads speeds every 2 ps. The signed motor torque is `motor_pN_nm * gain / 1.5`. Only the current and earlier speeds are available at a decision. Future commands and travel are labels.
* `placements` ranks 39 mounts per drawing in calibration. `matched` groups the two grids by drawing, placement test, position and direction in confirmation. `minus` and `plus` move the shafts 0.25 Å closer or farther. `step` keeps the selected spacing and uses full torque from rest. `robust` includes the three spacings with feedback.

## Reuse limits

Calibration uses even positions. The longer comparison includes the same starts and adds odd positions. A model trained on calibration must keep the two numerical resolutions together and distinguish the familiar prefixes from the reserved starts. Confirmation reveals the placement choices. These wheels also occur in earlier research. The public cases are suitable for practice and matched comparisons. The solver omits flexure, thermal noise, mounting costs, sensor costs and wear. The trial uses two parts by Tom Moore in our fixture and says nothing about the performance of a complete machine built to his design.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Body and tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
