# One Tooth on a CPU

On training question **333** the additive rule chose the right tooth and the wrong cut. Its answer increased the worst error by 11.86%. The best cut in hindsight, on that same tooth, reduced it by 1.10%. Both drawings weigh the same. The difference is in how the chosen cut interacts with its neighbors.

This [experiment](one-tooth.md) asks for a single revision to a 16-tooth gear. The [public reader](../src/atompile/repair_tables.py) needs NumPy, PyArrow and the One Tooth tables. Get the [measured training and test outcomes](https://huggingface.co/datasets/nicktitterton/atompile/tree/one-tooth) for the CPU examples below. The [players](https://huggingface.co/nicktitterton/nanollm/tree/tooth-repairers) are optional. The Spark [replay](../reports/tooth-repairers-replay.json) matched all 645,120 model scores and 12,480 decisions.

```sh
python scripts/download_experiments.py one-tooth
# For live model inference only
python scripts/download_experiments.py tooth-repairers
export MODELS=artifacts/experiments/tooth-repairers
export WEIGHTS=1fae7a5604e2a46e45862730325b3dcfb9fad610e9f0bcfddc208b5663cd69cb
```

## Play one request

Start with the [Tooth Combinations](combination-tables.md) observations. Each of 49 measurements covers a proposed gear or a one-tooth change to it. Choose the lowest *mean* cost cut at each tooth. Call the combined drawing action 0. For a new action choose one of the other cuts at one position, in order of increasing mean cost on that tooth. Ties use the smaller physical digit.

| Action | Position, starting at zero | New rank, starting at zero |
| ---: | ---: | ---: |
| 0 | No change | All 0 |
| 1, 2, 3 | 0 | 1, 2, 3 |
| 31, 32, 33 | 10 | 1, 2, 3 |
| 46, 47, 48 | 15 | 1, 2, 3 |

This player uses the 49 initial observations to estimate the combined effect. It reads only the training games and the list of unbalanced drawings. Begin with a local copy verified against the dataset report.

```python
from pathlib import Path
import json
from atompile import repair_tables as r

stamp = json.loads(Path("reports/one-tooth-dataset.json").read_bytes())
db = r.evidence(Path("artifacts/experiments/one-tooth"), sha256=stamp["sha256"])
blocked = r.source.w.exclusions(db)
probe = r.feedback(db, "train", 333)
estimate, illegal = r.g.guess(probe, blocked)
action = int(estimate.max(axis=1).argmin())
assert action == 31
assert r.submit(probe, 0) == "1011101130213000"
assert r.submit(probe, action) == "1011101130313000"
print(probe.draft, action, r.submit(probe, action))
```

Now open all 49 possible **answers**. Minimize the greatest squared torque error across the eight signed loads. There is a separate result per load, averaged over all 256 angles in training and 512 in test. Preserve full precision when comparing. Costs below are in (pN nm)².

```python
trial = r.play(db, "train", 333, blocked)
assert trial.best == 33
for k in [0, action, trial.best]:
    predicted = estimate[k].max() / probe.denom
    observed = trial.costs[k].max()
    print(k, r.submit(probe, k), round(predicted, 2), round(observed, 2))

# Load index 7 is the negative member of the fourth pair.
print(trial.payoff(action, 7))
```

| Action | Complete drawing | Predicted worst | Measured worst |
| --- | --- | ---: | ---: |
| Keep | `1011101130213000` | 40,068.71 | 39,638.39 |
| Change tooth 10 to rank 1 | `1011101130313000` | 39,603.74 | 44,341.27 |
| Change tooth 10 to rank 3 | `1011101130013000` | 39,705.33 | 39,202.78 |

The hardest load is −1,100 pN nm on all three drawings. The estimate prefers rank 1 by about 102. The measurements favor rank 3 by about 5,138. We chose this example **after inspection** because it has the largest loss from using the additive rule on the training set. The [training summary](one-tooth.md#how-much-can-one-repair-improve) includes every example.

## Read a whole split

Use `r.rounds(db, "train", blocked)` to iterate in request order. All 49 measured outcomes are available for each of 1,024 training and 480 test games. File offsets in `repairs` start at 49 times the request ID. Each row carries eight measured costs, eight estimated costs, missing and clipped counts, and flags for overlap, balance and the best possible decision. Divide costs by `probe.denom`. Both cost vectors already include the imbalance penalty. Negative additive estimates are possible even though measured loss is nonnegative.

The designer’s reward before regularization is the worst cost of keeping the drawing minus the average of the chosen drawing’s worst cost and its cost at the opponent’s load, all divided by 500. A higher reward is better. The main comparison uses **worst cost** with no rescaling. It charges a loss even if the opponent missed a weakness.

For scoring after submissions, `r.grades(db)` reads the saved logits and all outcomes and checks the individual decisions. It also reconstructs the control that copies a training action from the nearest request with the same register. Both layouts share observations, base scores and test displacements. Keep the 15 neighboring load bands of a site together. For independent tests create fresh placements before studying the published answers.

## Run one designer

Use the original training environment with the released reports. The first command replays one saved answer on a CPU, including the tester. The second uses the plain supervised adapter. Omit `--seed` for the base model.

```sh
python scripts/workshop/repair_tooth.py --mode guided --policy league --seed 2731503 --index 0
python scripts/workshop/repair_tooth.py --mode plain --policy supervised --seed 2731504 --index 0
```

For live inference append `--live --checkpoints "$CHECKPOINTS" --folder "$MODELS" --model-sha256 "$WEIGHTS"`. Use the pinned GPT-OSS-120B weights on CUDA. An indexed request keeps its original batch. For a new case use `--request input.json` in place of `--index`. Supply exactly the `request` and `feedback` objects from the same schema, using phase zero and two sets of 256 measurements. A new batch or different precision can change a close decision.

Each layout includes three seeds and four roles. Guided weights are at the root, plain weights under `plain/`. Read `architecture.json` inside that layout for paths and markers. Each designer reads all 16 sites relative to the base scores, compares the three changes at each site with rank zero and scores all 49 actions jointly. Guided adds the physical estimate before deciding. The two strategies use separate fitted weights.

## Export and replay

Use the [original training and submission directories](one-tooth.md#submit-before-scoring). Set `PARENT` to the full Tooth Combinations snapshot and `CHECKPOINTS` to the local base model directory. The builder reconstructs the outcomes from the parent angle tables. Subsequent game reads use only One Tooth. Use fresh output folders with no preexisting export receipts.

```sh
repair_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
job=scripts/workshop/pack_tooth_repairs.py
DATA=artifacts/experiments/one-tooth
python "$job" build --root "$PARENT" --companion "$(repair_digest "$PARENT/manifest.json")"
SHA=$(repair_digest "$DATA/manifest.json")
python "$job" audit --sha256 "$SHA"
python "$job" audit --sha256 "$SHA" --verify

job=scripts/workshop/export_repairers.py
MODELS=artifacts/experiments/tooth-repairers
python "$job" build --plain runs/one-tooth-plain --guided runs/one-tooth-guided \
  --predictions runs/one-tooth-read-1 runs/one-tooth-read-2 \
  --seal "$(repair_digest reports/one-tooth-choices.json)" --manifest "$SHA"
WEIGHTS=$(repair_digest "$MODELS/manifest.json")
set -- --folder "$MODELS" --model-sha256 "$WEIGHTS" --checkpoints "$CHECKPOINTS"
python "$job" audit "$@"
python "$job" audit "$@" --verify
python scripts/workshop/repairer_replay.py "$@" --record reports/tooth-repairers-replay.json
python scripts/workshop/repairer_replay.py "$@" --verify reports/tooth-repairers-replay.json
```

The CPU checks use the training traces, the actual adapter tensors and both copies of the joint predictions. The two GPU calls each reload the frozen checkpoint, regenerate the shared ranked prefix and compare every score before checking the worked model examples.
