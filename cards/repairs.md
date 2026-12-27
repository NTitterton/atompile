# AtomPile Repairs

Study how a language model changes a hydrocarbon transmission after seeing it run. Each record connects a geometric command to atom positions, a load, four measured outcomes and a decision. [The study](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md) uses GPT-OSS-120B to diagnose a fault and propose changes to both gears and their mounting.

Use the **train** records to study online learning, credit assignment and simulator rewards. A separate game, [AtomPile Rivals](https://github.com/NTitterton/atompile/blob/main/docs/rivals.md), supplies the supervised examples used before self-play. The **test** records here include comparisons with other policies. Keep all data from a given session together. The 95B model is an inference control. Its choices never entered training.

On all 192 test sessions, the [95B control study](https://github.com/NTitterton/atompile/blob/main/docs/repairs.md#did-the-readings-help-on-a-new-installation) found a +0.0027 score difference for readings versus no readings when installations changed. The 90% paired interval included zero. Restrict comparisons with the 120B policies to the first 96 sessions.

In those 96 sessions the [self-play adapter](https://huggingface.co/nicktitterton/nanollm/tree/repair) passed 294 of 384 starts after the installation changed. The supervised adapter passed 281. The paired score difference was +0.0162, with a 90% interval of −0.0039 to +0.0377. Both models kept the same geometry in 88 sessions. The [full comparison](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#did-self-play-improve-repairs) includes an engineering rule which passed 308 starts.

{{COUNTS}}

## Read a self-play decision

```python
from datasets import load_dataset

def rows(name, split="train"):
    return iter(load_dataset("nicktitterton/atompile", name, revision="repairs",
                             split=split, streaming=True))

case = next(rows("decisions"))
print(case["prompt"])
print(case["grade"], case["choice"])
responses = rows("replies")
for index in range(1, 5):
    reply = next(responses)
    assert reply["id"] == case["id"] and reply["candidate"] == index
    print(reply["code"], reply["passed"], reply["reward"], reply["advantage"])
```

A tester picks one of 32 installation offers for each of 12 lineages at every round. Candidate 0 is the parent. Candidates 1–4 are independent edits of that parent in the same installation. Join `decisions` with `offers` on `id` and with `launches` on `id` and `candidate`. The decision's `choice` identifies the highest training reward among the five, with earlier candidates winning ties. Each lineage continues with that build. Do not treat later decisions as independent of earlier ones.

A reply is six three-digit values. The [layout](provenance/layout.json) lists the legal values at each position and the diagnoses. The first diagnoses a failure. The next two set the driver and follower cuts. The remaining three index changes to shaft spacing, axial displacement and tooth register. See [the exact increments and clipping](provenance/rivals.json). The 6 × 61 `probabilities` matrix stores conditional probabilities at the sampled prefix of each field, with zero for invalid tokens. It does not describe the probabilities after different choices. The advantage subtracts the mean reward of the three other proposals from that of the current proposal.

## Compare two edits

In `sessions` each starting machine receives two successive repairs on the same installation. `edits` contains both proposals with their inputs. The 120B policies have probabilities. The [NemoChonk comparison](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#license) has constrained numeric choices and counts only. The geometry and rule controls have no language-model prompt or diagnosis credit. Join `attempts` by `id` with candidate 0 for the opening and 1 or 2 for the successive builds. Reused measurements appear wherever applicable.

The first 96 indices include the original GPT-OSS, the supervised adapter and the final league checkpoint. All 192 indices include the 95B model with measurements or blind, a geometric policy, local mutation and a fixed rule. `deployed` contains the selected builds and an additional opening control per installation. The `same` panel repeats the original duty and errors. The `transfer` panel keeps the pitch time and load and draws fresh mounting errors, starting tooth and diameter. Join `trials` by deployment `id`. Both panels use 5 fs, compared with 20 fs during the repair attempts. See the [120B deployment](provenance/selection.json), [other policies](provenance/controls-selection.json), [paired comparison](provenance/results.json) and [95B analysis](provenance/controls-results.json).

## Units and geometry

The nominal span and axial shift are in Å. The six installation fields are the starting tooth and five normalized errors in [−1, 1]. Span and axial offsets scale by 0.23 Å and 0.92 Å. Load is 925 + 275 times the load offset in pN nm. Pitch time is 42 + 10 times the pitch offset in ps. The interaction diameter multiplier is 1 + 0.01 times the diameter offset.

Each group contains the warm and cold forward and reverse launches. The measurements give signed load in pN nm, time in ps, work in eV, support reaction in nN and minimum separation divided by the interaction diameter. Unseated builds have no trajectory. A failed launch earns zero. The grade averages mean and worst credited delivery over the four launches. Only training adds a small utility term to the grade. See [the design and reward specification](provenance/repair-training.json).

The train split includes the shared `rotors`, `sites` and `bonds` tables for 44 valid cuts on each of S8 and H16. Local coordinates are in Å and site indices are zero-based within each part. Use [Drawings.pose](https://github.com/NTitterton/atompile/blob/main/src/nanollm/rival/drawings.py) to reconstruct a seated pair. The `receipts` tables contain the original JSON or gzip-compressed JSON byte records with digests for audit. The [recovery tool](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/pack.py) verifies the action and test histories without executing model code from this dataset. Raw hidden states and optimizer buffers are excluded.

All physical results assume rigid rotors and prescribed input speed, with a simplified pair interaction. The study tests repair within one geometry family. A successful launch does not certify chemical stability, lifetime or fabrication.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). The simulations use edited, hydrogen-capped versions. Retain the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source files](provenance/objects.csv)
