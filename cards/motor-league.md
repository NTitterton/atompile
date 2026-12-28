# AtomPile Motor League

Three designers try to build a rigid hydrocarbon gear pair that transmits work under a steady torque. The tester chooses difficult combinations of alignment, tooth register, load, speed and contact diameter. Each parent faces four starts. Four proposed changes face the same starts. Both shafts have inertia and can accelerate. The records include failures, null moves and losing replies.

[Experiment](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md) · [Motor Repair adapter](https://huggingface.co/nicktitterton/nanollm/tree/motor-repair) · [Prior prescribed-speed league](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs)

{{COUNTS}}

## Which split should I use?

| Split | What it measures | Grouping |
| --- | --- | --- |
| `train` | Online 120B, supervised 120B with fixed weights, and local mounting mutations with the known cuts 000 and 059 | Keep each 24-round lineage together. Reuse Motor round zero for Frozen. |
| `validation` | Every terminal lane, each original build and three selected gear mountings under steady torque | All designs see the same 24 installations. |
| `test` | One machine per method and the three fixed mountings on 192 new installations at 5 fs | `refine` and `endurance` IDs repeat subsets at 2.5 fs and over three times the duration. |
| `editor` | First 120B reply on 96 further requests | `readings` at 20 fs and `live` at 5 fs share one installation. Held out from both training and selection. |
| `assignment` | The same 96 installations with Motor's answers reassigned within opening | Keep together with `editor`. Of 1,088 starts here, 636 already appear in `editor` and 452 are additional. |

The repair token sequence contains a diagnosis and five design fields. Fault 007 covers ratio, mean speed and late speed. The `known` search copies the measured diagnosis. Its correctness column is null. The first Motor and Frozen round is identical, stored once under `motor.000`. This gives 852 distinct parent decisions, 3,408 replies, 27,264 offers and 17,040 physical starts in training. The terminal machines from the earlier speed-controlled search also participate in validation.

## Results on new installations

The [hardware test](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md#did-training-under-torque-improve-the-machine) used 192 new installations. The winner from steady-torque training passed all four starts on 16. The fixed-speed winner passed on 14 and the best original opening on 24. The mean score difference between steady-torque and speed training was +0.0030, with a paired 90% interval of −0.0251 to +0.0311. The result leaves the advantage of changing the training motor uncertain.

Only two installations passed all four starts with both winners. [Halving the timestep](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md#does-the-ranking-depend-on-timestep-or-duration) changed 34 of 576 individual outcomes across six builds, with every all-four verdict unchanged. Over triple the duration, Motor and Speed each passed all four starts on 2 of 32 repeat installations and Frozen did so on 7.

The [single-edit test](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md#did-one-motor-repair-help) asked a different question. On 96 additional requests the last Motor adapter passed 179 of 384 starts, versus 154 for the supervised editor and 171 for Speed. Its average score improved by 0.0393 over supervision [0.0151, 0.0643]. One of the six openings supplied about 78% of this gain. Only seven Motor repairs passed all four starts. The first field always predicted a clearance problem, the most frequent diagnosis.

In an [exploratory check](https://github.com/NTitterton/atompile/blob/main/docs/motor-league.md#did-the-editor-match-repairs-to-installations), a fixed edit using cuts 000 / 059 at the original shaft positions passed 173 starts and all four on six installations. Motor's score advantage was +0.0121, with a paired 90% interval of −0.0133 to +0.0373. Giving the same edits to different installations with the same starting design matched or beat Motor in 873 of 8,192 shuffles. The results leave the value of matching a specific repair to the installation uncertain.

## Join the rows

- For `train` the decision ID is `arm.round.lane`. Join `decisions`, `offers` and `replies` on `id`. The `choice` and `candidate` columns use zero for the parent and 1 through 4 for the replies. For each candidate, join to `measurements` on both `id` and `candidate`. Each probability matrix has six rows and 61 columns corresponding to numbers 000 through 060.
- For validation and the held-out measurements, `members` gives the physical candidate for every group and lane. Join to `panels` and `measurements` on both keys. Several methods can have the same candidate. `edits` has one row per editor request and policy. Its `observation` points to the coarse installation and `id` to the fine one.
- Each `assignment.XXXX` pairs with `live.XXXX`. The `motor` entry uses the chosen repair. The `rule` entry uses cuts 000 / 059 and keeps the mounting. For `assigned`, lane *j* uses Motor's proposal for request *(XXXX mod 6) + 6j*. Keep all 16 lanes even when answers coincide. The receipts in this split cover only the extra measurements. The others are in `editor`.
- The smallest unit of comparison is an installation. Each has forward and reverse tests both warm and from rest. The score is half the mean plus half the minimum work credit across those starts. The reward in training also includes a proximity bonus. A failed run gets zero work credit.
- The `receipts` table carries original bytes with checksums for reconstruction. This includes reduced trajectories and every retained velocity, angle, force and torque. The [verifier](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/pack_motor.py) reconstructs the panel assignments, tester actions, seeded samples, greedy decisions and scores. It does not require the base model or training caches.

## Inspect the first decision

```python
from datasets import load_dataset

decisions = load_dataset("nicktitterton/atompile", "decisions",
                         revision="motor-league", split="train", streaming=True)
decision = next(iter(decisions))
assert decision["id"] == "motor.000.00"
print(decision["prompt"])
print(decision["choice"], decision["selected"])
```

The installation coordinates in structured rows are normalized to the [Rivals limits](https://github.com/NTitterton/atompile/blob/main/configs/rivals.json). Launch data use Å, ps, pN nm, nN and eV. The sign of the load selects the direction. The torque is half the signed load. Power at the brake can include oscillation. Read it beside the signed speed, starting condition and acceptance checks. Rigid mechanics alone cannot demonstrate that a design would be stable or efficient in a physical machine.

The atomic geometries derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The source files are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). The changes include removing surface sites, capping exposed bonds with hydrogen, changing shaft positions and simulating the assembly. Retain the [original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
