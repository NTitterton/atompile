# AtomPile Designer Controls

Does the designer need to learn during the search? Start two copies of the same supervised GPT-OSS-120B model. Both copies can retain a better machine after seeing the simulator results. Only one can change its weights. Two additional searches use random mutations. Each search gets the same 5,760 simulated launches and trains its own tester to select difficult installations. See the [protocol](https://github.com/NTitterton/atompile/blob/main/docs/controls.md), [selection](provenance/selection.json) and [measurements](provenance/results.json).

On 192 new installations at prescribed speed, the winner from updating GPT-OSS passed all four starts on 144, compared with 137 for the frozen winner. The paired score difference of +0.02004 had a 90% interval of −0.01091 to +0.05121. The local search with known cuts also reached 144. These measurements cover one run per designer. [Results and limitations](https://github.com/NTitterton/atompile/blob/main/docs/controls.md#did-updating-gpt-oss-improve-the-machine)

## Find the four searches

| Search | Source of proposals | Where to find its training records |
| --- | --- | --- |
| `online` | The designer updates after each round | All 24 rounds in [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) |
| `frozen` | The supervised designer keeps its weights fixed | Shared round 0 in Repairs, rounds 1–23 here |
| `local` | Random local mutations of the cuts and mounting | All 24 rounds here |
| `known` | Random changes to the mounting with cuts 000/059 taken from previous work | All 24 rounds here |

The 71 new rounds contain 852 decisions, 3,408 proposals and 17,040 simulated launches. The training observations are sequential. Each of the twelve lineages inherits the design that earned the highest reward at the previous step. The two copies of each opening and the different searches share random draws. Avoid splitting related paths between training and testing.

{{COUNTS}}

Join `decisions`, `offers`, `replies` and `launches` by `id`. The ID contains the arm, round and lane. The parent is candidate 0 and the replies are candidates 1–4. Each reply specifies a diagnosis, two tooth cuts and three mounting moves. The [edit grammar](https://github.com/NTitterton/atompile/blob/main/src/nanollm/rival/program.py) maps each numeric code to an edit. Each of the six probability vectors is conditional on the sampled prefix. In `local` and `known` the diagnosis is copied from the observed fault and `correct_diagnosis` is null. The tester picks one of 32 offers before generating any replies. The `receipts` table contains the original JSON records for replay, including four for the shared initial round. Count that round only once.

## Compare the machines

On 24 validation installations, each search chooses one of its twelve survivors. `original` chooses among the six starting machines and `rule` uses starting machine 5. The validation labels end in a slash followed by an index within that search. The test labels refer to the fixed winners. One physical build can have several labels.

```python
from datasets import load_dataset
from statistics import fmean

rows = load_dataset("nicktitterton/atompile", "panels", revision="designer-control",
                    split="test", streaming=True)
scores = {}
for row in rows:
    if row["id"].startswith("test."):
        for role in row["labels"]:
            scores.setdefault(row["id"], {})[role] = row["score"]
assert len(scores) == 192
print(fmean(x["online"] - x["frozen"] for x in scores.values()))
```

Join `panels` and `measurements` on `id` and `candidate` within each split. The test split has 192 installations at 5 fs, plus repeats for the first 24 at 2.5 fs (`refine.`) and the first 32 over three output turns (`endurance.`). Keep repeats with their original installation. Each machine faces four trials, forward and reverse, at speed and from rest. Score is the average of the mean and minimum credited work fractions. Failures earn zero. `evaluations` contains one complete JSON record per installation and panel. The paired intervals cover installation variation for this one run of each search.

Use the [Repairs rotor drawings](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) to recover local geometry. Span and axial shift are in Å. An installation contains the starting tooth and five normalized deviations. The [configuration](provenance/rivals.json) defines their ranges. Measurements use pN nm for torque, ps for time, nN for force and eV for work. These simulated rigid gears have a prescribed input speed. Even a high score cannot certify physical stability or fabrication.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). The simulations use modified parts with hydrogen caps. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Sources](provenance/objects.csv)
