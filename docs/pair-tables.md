# One more measurement on a CPU

Training question **333** has a hidden opportunity. After measuring the draft and its 48 single changes, we can guarantee a worst cost of 39,801.02 (pN nm)². Each of 432 nearby pairs looks *worse* under a simple sum of those changes. Should the designer spend its last simulation anyway?

The [Pair Trial study](pair-trial.md) uses the same measurements as [One Tooth](repair-tables.md), with a different center and permitted moves. This example uses the earlier question 333 for comparison. We already knew that the effects of edits could interact here. These are measured training results. The [test results](pair-trial.md#did-the-extra-trial-beat-the-simple-sum) also include the cases where keeping the current gear worked best.

## Propose a change

Get the [public pair-trial tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/pair-trial) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py pair-trial
# For live model inference only
python scripts/download_experiments.py pair-designers
export MODEL=artifacts/experiments/pair-designers
export MODEL_SHA=9651621fea3d7441da5cac2e91826c1926c96ca1c6e81e6e03f3cae5230ff0ac
```

Use [the reader dependencies](data.md#install-just-the-reader). Begin with a verified copy of the Pair Trial tables. The [reader](../src/atompile/pair_tables.py) separates the prompt from the outcomes. This policy reads the draft, all single observations and the balance exclusions. It makes one choice before asking for any trial cost.

```python
from pathlib import Path
import json
from atompile import pair_tables as t

info = json.loads(Path("reports/pair-trial-dataset.json").read_bytes())
db = t.evidence(Path("artifacts/experiments/pair-trial"), sha256=info["sha256"])
blocked = t.source.w.exclusions(db)
p = t.observe(db, "train", 333, blocked)
estimate, _ = t.g.guess(p, blocked)
words = t.g.catalog(p.draft)
near = t.K + t.g.order(p)[1]
action = t.g.choose(estimate[near], words[near])
print(action, t.submit(p, action))

game = t.trial(db, "train", 333, blocked)
print(game.baseline, game.play(action, 6))
```

The action is **280**. It changes teeth 10 and 12 from the original draft. Even though the prediction is accurate here, the trial loses. The incumbent stays installed.

## What does an interaction change?

Compare the alternatives after the choice. Every row specifies two changes from `1311111133222300`. The last column includes the fallback. The nearest and median lookups use the seven other training installations with the same register.

| Selection | Action | Trial drawing | Additive estimate | Actual trial | After fallback |
| --- | ---: | --- | ---: | ---: | ---: |
| Additive | 280 | `1311111133321300` | 39,854.27 | 39,854.27 | 39,801.02 |
| Median | 29 | `1031111133222300` | 41,151.87 | 40,885.63 | 39,801.02 |
| Nearest | 271 | `1311111133302300` | 40,011.12 | 39,708.55 | 39,708.55 |
| Best in hindsight | 270 | `1311111133312300` | 39,988.19 | 39,689.64 | 39,689.64 |

The last pair changes adjacent teeth 10 and 11. At the worst load of +1,100 pN nm the combined result is **298.55** below the additive prediction of the peak. That changes an apparent loss of 187.18 into a gain of 111.37. The gain includes no mass change. On training question 0 even the best nearby pair falls short, so keeping the starting gear is necessary.

```python
best = game.best_trial()  # uses all outcomes
for j in (6, 1):
    print(game.play(best, j))
```

Load 6 pays the designer 111.3742 divided by 150, about 0.7425. The much easier load 1 pays 1.1137. The tester wants the smaller payment. Both lead to the same installed gear. The reported engineering metric uses the worst load over all eight.

## What is in each table?

- `games` provides 1,024 training and 480 test questions. Each includes the incumbent calculated from the 49 observations and the exact prompt. Keep the current game's trial answers hidden until the proposal is committed.
- `trials` has 432 rows per request. Use `432 * id + action` within a split. Action `27 * i + 9 * d + 3 * a + b` has start `i`, printed code `10 + 9 * d + 3 * a + b` and gap `1 + d`. Indices `a` and `b` identify alternative cuts sorted by the mean single measurement. The `physical` index uses digit order instead and lets the transfer rules align moves across nearby installations.
- `checks` holds a digest of all 1,129 outcomes on each request. Sparse exceptions give any missed and clipped counts for the 697 known drawings. Each trial row carries its own counts. Divide integer costs by `p.denom` to get (pN nm)². The imbalance charge already appears in the cost.
- `decisions` contains 13 score vectors per test request. Recompute the reported decisions and grades with `t.grades(db)`. The two control lookups need the training split.
- `rotors`, `edits`, `layouts` and `excluded` give the [same parts and geometry limits](combination-tables.md) used for the contact calculations.

Use `t.rounds(db, "train")` for sequential reading. The [exporter](../src/nanollm/workshop/pair_archive.py) rebuilds each outcome from the signed measurements in Tooth Combinations and verifies both ways of summing them. A reader of these tables needs no second snapshot. Keep neighboring loads and shared assemblies together when splitting. The public questions and answers are practice material.

## Run a designer

The public readout and replay scripts use the [training environment](../AGENTS.md#checks). The default command recovers one answer from the saved scores without loading model weights. For live inference set `CK` to the original checkpoint directory and use a verified model snapshot in `MODEL`. Index 0 below refers to a test request. It has two angular phases. The worked training example above uses one.

```sh
player=scripts/workshop/try_pair.py
python "$player" --index 0
python "$player" --index 0 --policy direct --seed 2731504
python "$player" --index 0 --live --folder "$MODEL" --checkpoints "$CK" \
  --model-sha256 "$MODEL_SHA"
```

For a new probe set, supply `--request file.json` in place of the index and keep `--live`. The file needs only the `request` and `feedback` objects in the example schema. The eight loads follow from the first magnitude in steps of 25 pN nm. Supply both signs and both angular phases for the measurements. The call returns one proposed trial. Measuring it and deciding whether to keep it are separate operations.

A published index preserves the original batch of 16. A fresh request runs by itself and may have slightly different numerical scores. Use one adapter for the designer, another for its tester, and unmodified base logits computed in that batch. A language generation call cannot implement this readout. See [the inference code](../src/nanollm/workshop/pair_designer.py) and [the decoder](../src/atompile/pair_moves.py).

## Export and replay

The [data export](../scripts/workshop/pack_pair_trials.py) uses the Tooth Combinations tables as the companion. For a fresh build use a clean export destination and put the prior export and audit receipts aside. `PAIR` holds the new trial data. `WORK` is the training directory used [here](pair-trial.md#train-and-replay). After the build, use `DATA_SHA` and `MODEL_SHA` from the respective manifest files. The model archive carries twelve adapters, the actual scores in both runs, and the training trace for every seed. It omits the frozen 120B base.

```sh
bundle=scripts/workshop/pack_pair_trials.py
python "$bundle" build --root "$TABLES" --companion "$COMPANION_SHA" --folder "$PAIR"
python "$bundle" audit --folder "$PAIR" --sha256 "$DATA_SHA"
python "$bundle" audit --folder "$PAIR" --sha256 "$DATA_SHA" --verify
pack=scripts/workshop/export_pair_players.py
seal=$(sha256sum reports/pair-trial-choices.json | cut -d' ' -f1)
python "$pack" build --models "$WORK/models" --predictions "$WORK/first" "$WORK/second" \
  --folder "$MODEL" --seal "$seal" --manifest "$DATA_SHA" --archive "$PAIR"
set -- --folder "$MODEL" --model-sha256 "$MODEL_SHA" --checkpoints "$CK"
python "$pack" audit "$@" --archive "$PAIR"
python "$pack" audit "$@" --archive "$PAIR" --verify
python scripts/workshop/pair_designer_replay.py "$@" --verify reports/pair-designers-replay.json
```

The package audit rebuilds the training labels from the game tables, checks the LoRA projections and repeats the objectives on CPU. The last command requires the original GPU software stack and a saved replay. Choose `--record` and a new path for a fresh replay. Require both the raw readout for every position and the first standalone example to match.
