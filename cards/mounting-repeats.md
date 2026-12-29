# AtomPile Mounting Repeats

If two simulations disagree, which outcome should a designer learn from? This training supplement follows the **same 128 installations** through four step sizes, then checks 64 of them over three times the requested travel. It preserves conflicting outcomes. No test choices, model predictions or held-out installations enter the tables.

[Read the comparison](https://github.com/NTitterton/atompile/blob/main/docs/mounting-repeats.md) · [Earlier Shims games](https://huggingface.co/datasets/nicktitterton/atompile/tree/shims) · [Plan](provenance/plan.json) · [Results](provenance/results.json) · [Rebuild the labels](https://github.com/NTitterton/atompile/blob/main/src/atompile/mounting_labels.py)

{{COUNTS}}

## What repeats?

Every installation uses an intact S8 hydrocarbon driver and an H16 follower cut with row mask 963. The first three action letters choose fixed shaft offsets and registers. The next three adjust these for measured installation errors on a discrete grid. Keep one choice through all eight starts. Test prescribed speed then steady torque, each forward and backward, in motion and from rest. The joint score is the average of the fraction of starts passed and an indicator for passing all eight.

Across 128 paired installations, choosing uniformly among the best 5 fs mountings and measuring at 1.25 fs cost **0.01619 points** of joint score on a 0–1 scale compared with choosing after seeing the finer measurements. The 90% paired bootstrap interval was 0.01123 to 0.02174. The set of best letters changed on 60 sites. At 12 installations, none of the 5 fs winners remained best. Of 3,048 distinct torque starts, 315 changed pass decision. Both runs covered 16 pitches.

| Panel | Paired training IDs | Pitches | Maximum timestep |
| --- | --- | ---: | ---: |
| train | 4–131 | 16 | 20 fs |
| resolution | 4–131 | 16 | 5 fs |
| half | 4–131 | 16 | 2.5 fs |
| quarter | 4–131 | 16 | 1.25 fs |
| long | 4–67 | 48 | 5 fs |
| deep | 4–67 | 48 | 1.25 fs |

Together the panels contain 30,432 distinct launches. The first 12,192 are the original paired training measurements in Shims. The remaining 18,240 are new. Keep **every appearance of an installation** on the same side of a split, including its earlier records in Shims. The longer runs reuse a prefix of the same sites.

## Use a training example

```python
from datasets import load_dataset

examples = load_dataset("nicktitterton/atompile", "labels",
                        split="train", revision="mounting-repeats", streaming=True)
row = next(iter(examples))
print(row["id"], row["prompt"])
for letter, outcomes in zip("ABCDEF", row["short"]["agreement"]):
    print(letter, "".join("?" if x == -1 else str(x) for x in outcomes))
```

The three finer 16-pitch runs define `short`. The same runs plus both longer ones define `extended`. Neither target uses 20 fs.

- An agreement of 1 means every run passed that start and 0 means every run failed. **Mask −1** if training on stable decisions. It marks a disagreement. `minimum` and `maximum` are observed joint scores per letter. `winners` is the intersection of the best letters across all included panels. An empty list means they have no common winner. A null extended target means the longer runs were never requested.
- `games` gives every measured six-by-eight game. Use the numeric suffix of `id` to match panels. The six `candidate` indices point to distinct physical machines at that installation. Two installations need only three builds because rounded corrections are zero.
- Join each full panel ID and candidate number in `measurements` to a drive and case. Units include Å, ps, nN, pN nm and eV. Join `windows` on the same full ID, candidate and case for long torque runs. Angles are output radians at 8, 16, 24 and 48 nominal pitches. Early and late speed divide signed angular displacement by its target. First crossing indices are zero-based. A null index means no observed crossing. Check status and elapsed steps before interpreting partial runs.
- `rotors` holds the two finished atomic graphs with zero-based bonds. `receipts` carries the compressed JSON records and digests needed for the [independent table audit](https://github.com/NTitterton/atompile/blob/main/docs/mounting-repeats.md#rebuild-the-training-supplement).

This exploratory comparison was planned after inspecting the first 20 and 5 fs measurements. The reported ranges describe one rigid simulation family. Numerical agreement alone cannot validate a force law, flexible operation or whether the transmission can be made.

The simulated machines derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We cut surface rows on H16, capped broken carbon bonds with hydrogen, assembled the rotors and integrated their motion. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Source objects](provenance/objects.csv)
