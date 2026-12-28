# AtomPile Mounting Changes

Which change in the placement of two gears helped them transmit work? The two validation winners in [Fixed Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-gears) used the same cuts. One came from GPT-OSS-120B self-play, the other from the initial machines. They differed in all three mounting settings. We built each of the six remaining combinations and ran it on exactly the same 192 installations. [Study and limitations](https://github.com/NTitterton/atompile/blob/main/docs/mounting-changes.md) · [Measured contributions](provenance/effects.json)

A label such as `101` means to take the first and third settings from the self-play winner and the second from the starting winner. Every machine uses the intact S8 and cut 059 on H16.

| Digit | Setting | 0 | 1 |
| --- | --- | ---: | ---: |
| First | Span, Å | 82.10 | 81.50 |
| Second | Axial offset, Å | −2.00 | −5.75 |
| Third | Register, teeth | 0 | 5 |

**The spacing and axial changes worked together.** The original mounting passed all four starts on 124 of 192 installations. Using only the narrower span gave 114. Changing only axial position gave 65 and changing only register gave 103. Narrowing the span and moving the follower along its shaft together gave **146**. The full self-play mounting gave **149**. All eight builds use identical cuts.

Averaged over the six possible orders, the span change contributed +0.10257 of the +0.11301 score gain. At the original axial setting and register, the same change lowered the score by 0.05923. See [all twelve conditional effects](https://github.com/NTitterton/atompile/blob/main/docs/mounting-changes.md#when-did-each-change-help) before applying a setting in isolation.

{{COUNTS}}

## Match the measurements

The test split contains only the six new machines. Download the corresponding test split of Fixed Gears to add the two endpoints. Keep only its `test.` IDs and find `original` and `trained` in `labels`. A row may have several labels. Each ID denotes an installation. Candidate numbers have meaning only within an edition. This example measures the effect of changing span before and after the other two settings.

```python
from datasets import load_dataset
from statistics import fmean

cases = {}
for branch in ("fixed-gears", "mounting-changes"):
    rows = load_dataset("nicktitterton/atompile", "panels", revision=branch,
                        split="test", streaming=True)
    for row in rows:
        if row["id"].startswith("test."):
            for label in row["labels"]:
                if branch == "fixed-gears":
                    label = {"original": "000", "trained": "111"}.get(label)
                if label:
                    cases.setdefault(row["id"], {})[label] = row["score"]
assert len(cases) == 192 and all(len(v) == 8 for v in cases.values())
for before, after in (("000", "100"), ("011", "111")):
    print(before, after, fmean(x[after] - x[before] for x in cases.values()))
```

Join `measurements` by `id` and `candidate` within an edition. Each panel row has four starts, forward and reverse, at speed and from rest. The score averages the mean and worst of the four credited work fractions. A failed start earns zero. `evaluations` retains a complete JSON record per installation. The [reader](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/pack_mountings.py) replays the comparison from these records and the parent observations.

The installation specifies the starting tooth and five normalized errors with ranges in [the simulator configuration](provenance/rivals.json). Use Å for distances, pN nm for torque, nN for forces, ps for time and eV for work. The simulation uses rigid rotors at prescribed input speed. This is an analysis of one measured design difference. It cannot validate a new machine chosen by looking at these outcomes.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). The simulations use modified parts with hydrogen caps. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Sources](provenance/objects.csv)
