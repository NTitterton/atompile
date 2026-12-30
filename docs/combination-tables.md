# Choose 16 cuts after 49 measurements

The [Tooth Combinations experiment](tooth-combinations.md) separates what a designer can see before acting from what a simulator needs to grade a design. The public [tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-combinations) include both versions of every prompt. The [players](https://huggingface.co/nicktitterton/nanollm/tree/combination-players) are optional. Reloading the adapters on the Spark reproduced all [645,120 scores and 12,480 decisions](../reports/combination-players-replay.json).

```sh
python scripts/download_experiments.py tooth-combinations
# For live model inference only
python scripts/download_experiments.py combination-players
export MODEL=5431401835631a253c293c409ba363feb71c1a918be9919d9c520e1ecfc2ea2f
```

The examples below use the data alone. For the model commands, see [Recover one designer's move](tooth-combinations.md#recover-one-designers-move).

A **game** includes the installation, a 16-digit gear, eight signed loads and the costs of 49 drawings. First comes the proposed gear. Then, for each tooth in order from 0 to 15, come its three alternative cuts in ascending physical order. All other teeth retain their starting values. Costs in this table are sums of squared ticks before the balance penalty.

A **panel** covers every possible combination of cuts that affects a particular angle. At most four nearby teeth matter. Read panels when grading, generating targets or training from a simulator. A model playing under the rules sees only the feedback in the game. It cannot ask for new panel entries until it has submitted its full drawing.

## Read the two versions of a prompt

The following examples use a local snapshot with a trusted digest from the release. They also work on a checkout after running the packaging commands below.

```python
import json
from pathlib import Path
from atompile import combination_tables as t

stamp = json.loads(Path("reports/tooth-combinations-dataset.json").read_bytes())
db = t.evidence(Path("artifacts/experiments/tooth-combinations"), sha256=stamp["sha256"])
row = next(t.rows(db, "games", "train"))
obs = t.feedback(row, "train")
assert len(row["costs"]) == 49
assert obs.costs.shape == (16, 4, 8)
assert obs.pack()["costs"][0] == obs.original.tolist()

print(row["physical"])
print(row["ranked"])
print(obs.draft, obs.order[0].tolist())
```

The first question asks for actual cut IDs. The second asks for positions in each tooth’s sorted list. Both show the same measurements in the same compact form. The unrounded feedback lets a reader recover every list and check ties. After decoding, the physical word always uses cut IDs. The eight positions available to an opponent retain their meaning across both versions.

## Score a population on a CPU

```python
import numpy as np

env = t.Match.read(db, "train", 0)
assert env.verify() == 16
req, obs = env.observe(0)
original = obs.draft
independent = t.q.encode(obs.order[:, 0])
scores = env.all_costs(0, [original, independent])
assert scores.shape == (2, 8)
assert scores[0].tolist() == env.evaluate(0, original)["cost"]

answer = env.play(0, original, 0)
assert answer["load_pN_nm"] == 700
assert np.isclose(answer["cost"], 22089.952295617186)
assert answer["designer"] == -answer["tester"]
print(answer)
```

The first training site is identical to [Whole Pattern](pattern-tables.md). The draft costs 22,089.95 (pN nm)² at the first load. The designer receives −0.55225. Each design may use any word of 16 digits in 0–3. The grader charges a separate penalty for a displacement of the center of mass above 0.05 Å. The population method includes this penalty and accepts up to 65,536 words per call. It avoids materializing a separate trajectory for each word.

## What is in each split?

| Table | Partition | Contents |
| --- | --- | --- |
| `games` | train, test | 1,024 training requests and 480 test requests. Two prompts, draft, loads and single-edit costs per request. |
| `panels` | train, test | 64 training sites with 256 angles each at phase 0 and 38 signed loads. 32 separate test sites with 256 angles each at phases 0 and 1 and 36 signed loads. |
| `targets` | train | Balanced mean-cost optimum and numerical diagnostics for each training request. |
| `decisions` | physical, ranked | Submitted word or chosen load plus the raw readouts in prompt order. Each split has the base, nine trained designers and three testers on each test request. |
| `outcomes` | test | Results for seven controls, 20 submitted designs including both base layouts, and the optimizer with hindsight. Includes missing angles, clipping and the effect of combining edits. |
| `excluded` | geometry | 17,619 base-four codes that violate balance. |
| `rotors`, `edits`, `layouts` | geometry or source study | Original parts, local changes and the accompanying diameter and mixed-tooth examples. The [gear reader](gear-rims.md) can rebuild complete coordinates and bonds. |

The two prompts share one placement. The 16 training bands and 15 test bands of a site share readings. Count sites and distinct offsets when estimating uncertainty. Training also shares the original targets and panels with Whole Pattern. Do not count these as additional independent observations.

## Recover every angle

```python
env = t.Match.read(db, "test", 0)
assert env.verify() == 15
req, obs = env.observe(0)
ticks = env.rotation(0, obs.draft)
assert ticks.shape == (512, 8)
assert req.loads[:2] == (713, -713)
v = env.evaluate(0, obs.draft)
assert v["edits"] == v["overlap"] == 0
assert v["interaction"] == [0] * 8
```

The test starts at 713 pN nm, one unit higher than the earlier Whole Pattern test. Both phases use the same new placement. Within a phase, row `j` samples position `(2*j + phase)/32` in input pitches. The reader restores the 512 samples in increasing angle order. Training uses phase zero alone and starts at 700 pN nm. Signed loads alternate positive and negative. The magnitude increases by 25 pN nm after each pair. Band `b` selects eight columns starting at `2*b`.

Each tick is 0.001 pN nm of signed input torque error. The [cost code](../src/atompile/pattern_costs.py) separates the seven stop codes from finite values. It clips magnitudes above 3,000 pN nm and charges 6,000² at a missing angle. The balance penalty adds 6,000² per angle. Divide integer sums by the number of angles and by one million to obtain mean squared cost. Divide again by 200² for the tester’s reward and reverse its sign for the designer.

`interaction` is the actual sum before balance minus the prediction formed by adding the single-edit changes to the draft. A positive value means the combination was more costly than predicted. If no four consecutive teeth include two or more changes, all eight entries must be zero. The window can wrap across the seam. Unclipped sums use decimal strings to preserve integers larger than a signed 64-bit value. Missing readings give null.

## Rebuild and check the archive

Set `TRAINING` to the directory containing the original Whole Pattern training tables and `GRIDS` to the 64 new test phase files and their receipts. The [packer](../scripts/workshop/pack_combinations.py) requires both reports for the predictions and the grades. Run it in a fresh checkout without the generated package and receipts when rebuilding.

```sh
python scripts/workshop/pack_combinations.py build --training "$TRAINING" --root "$GRIDS"
SHA=$(shasum -a 256 artifacts/experiments/tooth-combinations/manifest.json | cut -d' ' -f1)
python scripts/workshop/pack_combinations.py audit --sha256 "$SHA"
python scripts/workshop/pack_combinations.py audit --sha256 "$SHA" --verify
```

The full audit checks the source and torque digests, reconstructs the allowed feedback, replays the seven controls and decodes both action orders. It regrades every drawing and resolves the balanced optimum again with the phases and tooth elimination reversed. For a smaller check, `t.grades(db)` reconstructs the comparison from the games, exclusions, decisions and recorded outcomes. That check relies on the saved optimum.
