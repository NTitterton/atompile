# AtomPile Repair Episodes

A GPT-OSS-120B designer and a tester play a two-round game. Each proposes changes to a simulated transmission or its installation. Every two rounds the designer gets the original machines back. This lets us [compare two training schedules](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#does-returning-to-the-starting-machines-help) with the same simulator and number of trials.

## Which records are new?

Each of 12 lanes starts from one of six S8–H16 transmissions. The designer sees a machine under load in both directions from rest and at speed. It tries four edits and keeps the best design, including the option to stay with the original. The next round uses a new installation. Both players keep learning across all 12 episodes.

**Rounds 0 and 1 are shared** with [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs). Their 24 decisions and 480 launches have a `shared_id` pointing to the original record. Drop rows where this field is present when combining the two training datasets. For every new round it is null. Indexing begins at zero.

```python
from datasets import load_dataset

def training(table):
    return load_dataset("nicktitterton/atompile", table, revision="repair-episodes",
                        split="train", streaming=True)

new = [row for row in training("decisions") if row["shared_id"] is None]
assert len(new) == 264
print(new[0]["prompt"])
print([row["code"] for row in training("replies") if row["id"] == new[0]["id"]])
```

Join `decisions` with the 32 installation `offers` and four `replies` by `id`. In `launches` candidate 0 denotes the parent and 1–4 the proposals. The six-token command gives the diagnosis, driver cut, follower cut, spacing increment, axial increment and change of register. [The grammar](provenance/layout.json) lists the legal values. On each prompt the training advantage compares a proposal to the other three using a shaped score. `grade` reports the unshaped score. Failed launches receive zero work credit. The score averages the mean and minimum work credit across four launches.

## Evaluation only

Keep all test rows out of training. Sessions 96–191 compare the two self-play schedules with the same supervised policy. The opening machine is also eligible. The [original control study](https://github.com/NTitterton/atompile/blob/main/docs/repairs.md#what-was-selected) used these sessions too. Its results are in Repairs. Use `index` to join sessions across policies and studies. Keep complete groups of four launches together.

`sessions`, `edits` and `attempts` record the two-step searches at 20 fs. Each of `deployed` and `trials` includes the opening and three selected machines on the original and the transfer installation at 5 fs. Multiple policies can share a measurement. The [audit](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/pack_reset.py) uses `receipts` and the original control records in Repairs to reconstruct the decisions and paired analysis.

On changed installations, the [reset model](https://huggingface.co/nicktitterton/nanollm/tree/repair-reset) passed 286 of 384 starts and the uninterrupted model passed 249. The paired score difference was +0.05174, with a 90% interval of [0.03072, 0.07442]. A rule that tries cuts 000/059 at the starting mounting and adopts them only on improvement selected exactly the same 96 machines as the reset model. [See the comparison with always installing those cuts](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#did-the-reset-policy-reproduce-a-single-cut-rule).

{{COUNTS}}

## Coordinates and units

Each of the 88 `rotors` has local `sites` in Å and `bonds` indexed from zero. The installed shaft span and axial position in a launch include the normalized errors scaled by 0.23 and 0.92 Å respectively. Load ranges from 650 to 1,200 pN nm in magnitude, with 32–52 ps per tooth. The interaction diameter multiplier ranges from 0.99 to 1.01. Energies use eV and support forces use nN. The rigid-body tests assume prescribed input speed. They cannot establish chemical stability or fabrication feasibility.

Based on Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). The simulations include edited versions with hydrogen caps. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source files](provenance/objects.csv)
