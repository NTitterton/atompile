# AtomPile Full Turns

One request specifies a pair of hydrocarbon gears, a load, support limits and a menu of 75 mountings. Choose a single mounting before seeing how it performs under disturbance. Use the tables to fit a placement policy, compare short tests with complete rotations or replay simultaneous choices against another policy.

This local research snapshot contains **10,944 questions**, **820,800 choices** and **147,072 distinct physical settings**. Several questions can grade the same motion. The 3,283,200 full-cycle grades and 29,548,800 short grades count decisions under conditions. They are dependent observations. The dynamics use rigid rotors with a prescribed driver. The measurements cannot establish lifetime, manufacturability or operating temperature.

{{COUNTS}}

## Read a training question

```python
from datasets import load_dataset

folder = "./full-turns"
def first(table):
    data = load_dataset(folder, name=table, split="train", streaming=True)
    return next(iter(data))

p, y = first("prompts"), first("cycles")
assert p["id"] == y["id"]
print(p["prompt"])
# Code 220 is the center mounting. It has index 15*2 + 3*2 + 0.
print(y["passed"][36], y["delivery"][36])
```

## Keep the roles separate

- Use `train` for supervised learning and `play` for self-play. Both cover the same five training gear pairs and share many motion records. The separate validation and test sets use two and three other pairs. Keep whole gear pairs together. Do not split the measurements randomly.
- `prompts` holds the exact question, SHA-256 text ID, gear pair, machine-readable brief and cohort. The brief is JSON with the grid coordinates, strides and support limit. Every other request table uses this ID order. A common center trial appears in the prompt. Additional feedback belongs to the referee.
- For evaluation, commit proposed codes before opening the corresponding outcome tables. Keep 336 `reserved` test requests separate from 624 `earlier` ones. The division refers to earlier full-cycle comparisons. All 960 already have short tests in AtomPile Machines. Positions are one-based within a gear pair, load and period. Reserved requests start at position 27. Individual motions can also appear in other studies.
- `states` is optional. It stores the final GPT-OSS-120B hidden vector of length 2,880 in float32, exactly widened from BF16. `native` contains 75 original logits. `other_log_z` is the log sum of exponentials over everything outside those 75 tokens. `max_other` is the largest such logit. These allow training an output adapter on a CPU. New prompts or a modified backbone require new forward passes. This archive contains no base model weights.

## Follow a grade back to the simulator

A code has three digits XYZ, including leading zeros. Use the prompt to decode the first two as spacing and axial offset. Z selects clock offset 0, 1 or 3. Index actions from zero with `15*X + 3*Y + Z`. [The menu](provenance/actions.json) lists the exact token IDs, units and condition order.

- `short` stores 75 × 36 pass flags and fractions of delivered work. The conditioned trials vary spacing, axial offset, load and pitch period over two pitches. `league` stores the earlier composite ranking score per action. Its objective varies with the request.
- `cycles` stores 75 × 4 pass flags, credited work fractions and integer motion addresses. Conditions in order are nominal, nearer under increased load, farther under increased load, then reversed from rest. Requested travel is the least common multiple of the two tooth counts in pitches. The time step is 0.005 ps. A trial can fail early or fail to start.
- `motions` stores raw physical results in first-use order within each split. Use the `train` motion table for both `train` and `play`. Use the corresponding split for validation and test. `cycles.motion[i][j]` is a zero-based row number within that motion table. Preserve order before filtering. Each motion has its own token derived from physical settings.
- For both horizons an inadmissible move earns zero delivery. Use the pass bit to distinguish failure from an admissible zero. The raw delivery fraction divides load work by positive input work plus any drawdown of stored energy. Check completion, work balance, support reaction, clearance, tracking and peak phase against the recorded gates. Missing physical values stay null. A motion can pass for one request and fail for another with a stricter reaction limit.

The training utility gives 75% weight to mean credited delivery and 25% to the worst case. A duel combines half the difference in utility with half a weighted vote across paired tests. Differences within 0.01 tie. See [the full policy](provenance/full-policy.json) for sampling and optimization and [the physics plan](provenance/full-turns.json) for the split protocol.

## Provenance

[Input receipts](provenance/full-states.json) · [Short trials](provenance/full-short.json) · [Supervision and play](provenance/full-train.json) · [Validation](provenance/full-validation.json) · [Test](provenance/full-test.json) · [Catalog](provenance/catalog.json) · [Input files](provenance/objects.csv) · [Original machine license](provenance/Diamond_Machine_Parts.LICENSE)

Derived from Tom Moore's Diamond Machine Parts and [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/tree/{{REVISION}}). Retain the source notices. Review the upstream terms before redistribution.

| Input | SHA-256 |
| --- | --- |
| AtomPile Machines manifest | `{{MACHINES}}` |
| [Complete schedule](provenance/full-menu.json) | `{{SCHEDULE}}` |
