# AtomPile Edit Credit

A proposed edit and a repair that actually worked can differ. Here you can reproduce two ways of selecting demonstrations and learn from pairs of competing machine designs. Every training prompt describes the two hydrocarbon rotors, the installation and what happened in four launches. Every response is an 18-digit command interpreted by the [same simulator](https://github.com/NTitterton/atompile/blob/main/docs/repairs.md#six-numbers-for-a-repair).

**Two training tables** stand on their own. The evaluation tables cover the same 96 sessions used for the earlier [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) comparison. Exclude them from fitting and tuning. All rows for a session are linked. Do not count each strategy, launch or time step as an independent machine.

{{COUNTS}}

## Read a preference

```python
from datasets import load_dataset

def rows(config, split="train"):
    return iter(load_dataset("nicktitterton/atompile", config, split=split,
                             revision="edit-credit", streaming=True))

p = next(r for r in rows("preferences") if r["eligible"])
assert p["chosen"][:3] == p["rejected"][:3]
assert p["chosen_score"] - p["rejected_score"] >= 0.01
print(p["prompt"], p["chosen"], p["rejected"])
```

For each of the 288 decisions in the original self-play run, `codes` and `scores` give all four sibling proposals and unshaped grades. Within one diagnosis we keep the largest advantage of at least 0.01. Earlier winners then earlier losers break ties. **{{PAIRS}} decisions** qualify. Other rows keep null pair fields. Candidate IDs `winner` and `loser` run from one through four. Subtract one for indexing a list. Both proposals can get the diagnosis wrong. The measured fault is in `diagnosis`. The [preference update](https://github.com/NTitterton/atompile/blob/main/docs/repair-credit.md#can-self-play-improve-a-filtered-model) only trains the last five groups of digits. Join `id` to the training decisions, replies and per-launch measurements in Repairs.

## Reproduce matched supervision

```python
examples = list(rows("supervision"))
assert len(examples) == 2304
for policy in ("gain", "random"):
    assert sum(r[policy] for r in examples) == 1147
    chosen = next(r for r in examples if r[policy])
    print(policy, chosen["id"], chosen["command"], chosen["score"])
```

Each command is evaluated exactly as written, without the continuous displacement used when exploring possible repairs. `gain` is true when the score strictly improves on `parent_score`. `random` selects as many commands within each seed, strategy and fault. The same command can receive both labels. Both fits learn the first number from **every** row. The mask applies only to the subsequent five numbers. See [the training weights](https://github.com/NTitterton/atompile/blob/main/docs/repair-credit.md#which-decisions-contribute-to-the-gradient). Join `id` to the [Rivals](https://huggingface.co/datasets/nicktitterton/atompile/tree/rivals) training decisions and exact command measurements.

## How much did the readings help?

For the original self-play policy, compare `blind_league` here with `league` in Repairs on the same session indices. On the transfer panel the [model with readings](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md#did-seeing-the-readings-help-on-transfer) passed 294 of 384 launches and the blind policy passed 258. They both averaged 65.52% delivered work on their 257 common successes. Both used an external selector with access to the simulation results.

## Where did a different register matter?

[Gain and Random](https://github.com/NTitterton/atompile/blob/main/docs/repair-credit.md#did-filtering-help-after-remounting) differed only in the follower register on 22 chosen machines. Across those cases Gain passed 86 of 88 original starts and Random passed 83. After remounting those counts fell to 75 and 78. For a failure on a cold forward start, compare `transfer.027.gain` and `transfer.027.random` in `deployed` and `trials`. The support reaction reached 8.38 nN with Gain and 7.57 nN with Random. The limit was 8 nN. Across **all** 96 installations the primary paired score difference on transfer was −0.00942 with a 90% interval of [−0.02156, +0.00160].

## Evaluate on two attempts

- `sessions` has the opening, installation, three scores and selected machine. `choice` is 0 for the unchanged machine, 1 for attempt one or 2 for attempt two. Earlier choices win ties. The second proposal always edits the first.
- `edits` includes prompts, commands and six conditional distributions in order 000 through 060. `candidate` runs from 1 to 2. The five strategies are `random`, `gain`, `preference`, `blind_sft` and `blind_league`. The last two are the original supervised and self-play policies asked to act without simulator readings. The controller measures the proposals for all five policies.
- `attempts` includes the four 20 fs launches for every candidate, including 0. Join by session `id` and `candidate`.
- `deployed` and `trials` use 5 fs steps. Join by deployment `id`. Use `index`, `panel` and `policy` for comparisons. The panel is `same` for the original installation or `transfer` for changed errors at the same duty. A repeated design can appear more than once because two policies chose it.
- `receipts` carries the raw JSON records used to check both new studies. Use the [audit instructions](https://github.com/NTitterton/atompile/blob/main/docs/repair-credit.md#replay-the-released-comparisons) with the pinned parent snapshots for the original control measurements, training masks and pairing decisions.

Positions use Å, time uses ps and the starting register is a follower tooth index from 0 to 15. The score is half the average credited load delivery and half its minimum over the four launches. A failed launch receives zero. The observations concern a rigid model of one S8–H16 pair. They are unsuitable as evidence of wear, chemical stability or manufacturability. For the atomic structures, see the rotor, site and bond tables in Repairs.

New data by Nick Titterton under CC BY 4.0. Credit Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) for the drawings and keep the MIT notice in `provenance`. The language model uses the [pinned GPT-OSS-120B base](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a).
