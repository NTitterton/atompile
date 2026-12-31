# Start Repairs

**Can you rescue more starts by changing one tooth?** A 16-tooth follower runs against the same eight-tooth driver under a nominal 925 pN nm brake. You get the cut on every tooth and 128 pass or fail observations for the starting drawing. You may change one cut. If the trial passes more starts, install the change. Otherwise keep the draft.

Read [how the players were trained](launch-repair.md) and [how the four cut shapes work](indexed-motion.md). The [filed rules](../configs/launch-repair.json) define the split, reward and two follow-ups.

## Try an edit

Get the [public start-repairs tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py start-repairs
```

For a smaller download, use the public questions on their own. The following commands keep a partial copy under `artifacts/tables`. If you have the full archive, you can point `evidence` at that folder instead. The test file contains 128 fresh drafts. The 16 familiar examples have their own split.

```sh
atompile download start-repairs --table requests test --limit-mb 2
```

```python
from atompile import start_repairs as repairs

db = repairs.evidence("artifacts/tables/start-repairs")
q = repairs.ask(db, "test", 0)
print(q["prompt"])
# A simple baseline. Change tooth zero to the next cut, with wraparound.
actions = [
    repairs.edit(item["draft"], 0, (int(item["draft"][0]) + 1) % 4)
    for item in repairs.questions(db)
]
assert len(actions) == 128
```

To score the saved choices add the trial file. Keep the same Python session or save the actions before reading the grades. The example below uses the choices above.

```sh
atompile download start-repairs --table trials test --limit-mb 6
```

```python
result = repairs.submit(db, actions)
print(result["mean"], result["improved"])
first = result["details"][0]
print(first["word"], first["installed"])
print(first["gained_codes"], first["lost_codes"])
```

The mean is the gain in passing starts per draft, out of 128, after fallback. The gained and lost codes describe the proposed drawing even if it was rejected. A change from 105 to 106 passes can still lose several starts. The 128 codes share one geometry, so compare policies by draft, keeping all starts for that draft together.

## Use the training games

[Fit the reference table](atombench-transfer.md#learn-a-repair-rule-from-one-training-file) using only the training trials. To play individual games with both agents, also fetch the training prompts.

```sh
atompile download start-repairs --table requests train --limit-mb 3
atompile download start-repairs --table trials train --limit-mb 12
```

```python
game = next(repairs.games(db))
print(game.task["draft"], game.target)
reward = game.payoff()
assert reward.shape == (48, 8)
print(game.play(int(reward.min(axis=1).argmax()))["change"])
```

In the simultaneous game, the designer chooses a replacement and the tester picks one of eight start types. Each type covers 16 openings. The reward for a net gain `g` and change `d` in the challenged type is `(g + 0.5 * clip(d, -g, g)) / 4`, with zero for a rejected change. This is the training payoff. The primary test compares starts gained after one trial. The supervised target breaks ties by worst change across types, passes with reserve and finally action order.

## Table guide

* `requests` includes prompts and initial Boolean pass vectors. IDs 0–511 are training drafts, 512–639 are fresh tests and 640–655 are examples. Reader indices start at zero within a split. Keep test trials, proposals and follow-ups out of training.
* `trials` has 32,144 rows in groups of 49. The parent has action −1. Actions 0–47 address teeth 0–15, three replacements per tooth in increasing order after skipping the original digit. To score a full drawing, convert it with `repairs.replacement(draft, proposed)`. The two hexadecimal masks use one bit per start with code zero in the low bit. The reserve mask imposes tighter constraints. The trace is a digest of the underlying readings.
* `starts/settings` maps each code to the opening, shaft angles and initial state. The code is eight times the opening plus the start type. Each opening has four speed-driven trials, then four torque-driven trials. The order within each group is moving forward, moving backward, rest forward and rest backward.
* `decisions` records 15 submissions per test or example. The 13 network readouts keep all 96,768 logits. The training table and the pool of three self-play designers have no logits of their own. Tester choices name start types and have no edited gear.
* `refinements/proposed` keeps both finer estimates for each distinct draft, table edit and pooled edit on the 128 fresh cases plus the uniform example. When the methods agree one row carries both labels for that timestep.
* `launches/direct` covers just the first fresh request and the uniform example, including previously published controls. `rotors/geometry` gives their atoms, local positions in Å and zero-based bonds. `plans/settings` includes the sealed rules, plans and reports. With all 13 splits available, `repairs.replay(db)` recalculates the training labels, reference table, choices and all three grades without loading GPT-OSS or a force solver.

The full neighborhood uses an interpolated 20 fs step. Only selected edits proceed to both 5 and 1.25 fs estimates, and only two cases to direct contact forces. The latter checks require the **same start** to pass at both steps. Both simulation methods keep each rotor rigid. No measurement here establishes device lifetime, thermal stability or successful fabrication. Every answer is public. Use a new sealed test set for independent model comparisons.

## Check or rebuild the full edition

The [packager](../scripts/workshop/pack_start.py) uses the published study files. Run in a fresh checkout without a dataset receipt or audit file. Supply the printed manifest digest for each check.

```sh
python scripts/workshop/pack_start.py build --folder "$DEST"
python scripts/workshop/pack_start.py audit --folder "$DEST" --sha256 "$HASH"
python scripts/workshop/pack_start.py audit --folder "$DEST" --sha256 "$HASH" --verify
```

Keep the [original drawing notice](../third_party/Diamond_Machine_Parts.LICENSE) alongside the credits for the edited gears and simulation results.
