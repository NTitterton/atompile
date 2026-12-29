# Play Whole Pattern on a CPU

One player specifies all sixteen teeth. The other picks the signed torque. Use the measured contact tables to try a drawing that the language model never proposed. Every permitted pattern is covered at each of the 96 fixed mountings. A new mounting needs a new simulation.

The [game](whole-pattern.md) and [reader](../src/atompile/pattern_tables.py) use one family of rigid gears. The challenge is to make the input reaction smooth as the machine turns. A low cost says nothing by itself about work delivered, starting from rest, wear or flexing under load.

## Try a round

Download the [data](https://huggingface.co/datasets/nicktitterton/atompile/tree/whole-pattern) for recorded actions and new scores on the existing grid. Add the [players](https://huggingface.co/nicktitterton/nanollm/tree/pattern-players) for deployment. The [GPU replay](../reports/pattern-players-replay.json) matched all 6,240 choices and 322,560 raw scores on the training host.

```sh
python scripts/download_experiments.py whole-pattern
export ROOT=artifacts/experiments/whole-pattern
export DATA=f00924115e71042aed150114bd7463eac547cb6d6ebd72e83fdf2299b4cbedaf
# Optional for the player examples below
python scripts/download_experiments.py pattern-players
export MODEL=a2ccc14d085bd6b5ccdbdaf787f09d8324e15aa1fe668e79cf5bc224979e6534
```

The build instructions below use a different variable for raw simulation inputs.

```python
from pathlib import Path
import os
import numpy as np
from atompile import gear_rims, pattern_tables as tables

db = tables.evidence(Path(os.environ["ROOT"]), sha256=os.environ["DATA"])
match = tables.Match.read(db, "train", 1)
request = match.observe(15)
print(request.loads)

word = "3010100233132320"
answer = match.play(15, word, 7)
print(answer)
assert answer["load_pN_nm"] == -1150
assert abs(answer["cost"] - 45578.97338910547) < 1e-8

lab = gear_rims.Rims.read(db)
drawing = lab.pattern(word)
print(drawing.pair_mDa / 1000, "Da")
print(drawing.mesh.follower.atoms.xyz.shape)

population = ["0" * 16, word, "0123" * 4]
raw = match.all_costs(15, population)
assert raw.shape == (3, 8)
assert raw[1].tolist() == match.evaluate(15, word)["cost"]
cost = raw / tables.c.DENOM
print(population[np.argmin(cost.max(axis=1))])
```

Training site 1 and band 15 give request 31. In this example load 7 costs the designer 45,578.97 (pN nm)². The two rewards are opposite, −1.13947 for the designer and +1.13947 for the tester. The follower coordinates are local to the rotor. They do not include the relative mounting or a fitted lag.

For a simultaneous match, give each policy only the request or `tables.game.prompt(request)`. Collect both replies before calling `play`. The player that minimizes worst-case cost has to choose one word **before** taking the maximum over loads. The last three lines compare three candidates using all loads. This is model-based search using observed costs. Keep that access separate from a single proposal without feedback.

## Read a panel

Each site has its own Parquet file. Each of its 256 rows contains a list of the teeth close enough to change the response and a flat list of signed readings. All atoms in the fixed part still contribute to the forces. Every assignment to the listed teeth has one reading per load. Ascending tooth indices form a base-four number, with the last tooth varying fastest. Within each assignment, loads advance from low magnitude to high, positive then negative. Adjacent bands overlap.

```python
panel = match.readings
readings = panel.at(word)
assert readings.shape == (256, 38)
signed = tables.c.torques("train")
column = signed.index(-1150)
v = readings[:, column]
stopped = v < -tables.c.MAX
for index in np.flatnonzero(stopped):
    print(index, tables.game.STOPS[int(v[index]) - tables.c.MIN])
torque_errors = v[~stopped] / tables.c.TICKS
print("completed angles", len(torque_errors))
```

The signed readings are in thousandths of a pN nm. Stop codes start at −2³¹. Never square those codes as observations. The [cost rules](../src/atompile/pattern_costs.py) clip valid magnitudes to 3,000 pN nm, charge 6,000² at a failed angle and add 6,000² to the mean for an unbalanced drawing. The raw sum from `evaluate` or `all_costs` uses squared integer ticks. Divide by 256 × 1,000² for mean cost in (pN nm)². Divide again by 200² for the tester reward. A batch can contain 1 to 65,536 words.

## Join the tables

| Table | Key | Contents |
| --- | --- | --- |
| `games` | Split and `id` | 1,024 training and 480 test requests. The shaft offsets are absolute settings in thousandths of an Å. The initial angle is in 32nds of an input pitch. |
| `panels` | Split, `site` and `angle` | The measurements for every allowed local assignment. There are 38 signed loads for training and 36 for test. |
| `targets` | Training `id` | Best balanced drawing for **mean** cost over eight loads. The cost is a sum over loads and angles in squared ticks. |
| `decisions` | Test `id` and `player` | Each designer's word or tester's load index and the logits used to choose it. |
| `outcomes` | Test `id` and `policy` | Eight measured costs with clipping and failure counts. Unclipped sums use decimal strings to avoid integer overflow. A missing value means an angle failed. Only the hindsight solutions have an optimizer skip count. |
| `checks` | Test `id` and `name` | Full-gear readings at 256 and 512 angles for selected comparisons. |
| `rotors`, `edits` and `layouts` | Drawing and parent identifiers | Stock rotors, cut and cap instructions and the catalog of drawings from [Small Rim](small-rim.md) and [Mixed Teeth](mixed-teeth.md). |
| `excluded` | `code` | 17,619 four-way patterns with a center shift above 0.05 Å. Read the code as a 16-digit base-four word, including leading zeros. |

Counts of requests, sites, distinct drawings, loads and angles mean different things. There are only four held-out offset pairs. All registers and overlapping bands at one pair share geometry. To test transfer, hold out whole offset pairs or another geometry family. The tables include the answers and the original questions. Use fresh conditions when scoring a new model blind.

## Build and check the archive

The [builder](../scripts/workshop/pack_patterns.py) needs the final recorded scores and both raw panel directories. Only the build requires the raw panels. The audit reads the checked tables and the study files in this checkout.

```sh
export ROOT=artifacts/experiments/whole-pattern
python scripts/workshop/pack_patterns.py build --folder "$ROOT" --root "$PANELS"
export DATA=$(python -c 'import json; print(json.load(open("reports/whole-pattern-dataset.json"))["sha256"])')
python scripts/workshop/pack_patterns.py audit --folder "$ROOT" --sha256 "$DATA"
python scripts/workshop/pack_patterns.py audit --folder "$ROOT" --sha256 "$DATA" --verify
```

The [audit](../src/nanollm/workshop/pattern_archive.py) reconstructs the original panel bytes, solves the training labels in reverse order and checks the reward arrays used to train the designers. It decodes the stored logits, scores all proposals again and repeats the hindsight optimization. Checking the direct readings against the compressed tables uses the same contact model. It does not validate the underlying interaction potential.

## Run a designer

Use a checkout with the [training environment](../AGENTS.md#checks). The [reader](../scripts/workshop/design_pattern.py) uses two modes. The first needs only the archived choices and logits. For a new prediction you also need the original GPT-OSS checkpoint, a CUDA host and the adapter directory. The commands below require the completed evaluation files.

```sh
python scripts/workshop/design_pattern.py --index 0
python scripts/workshop/design_pattern.py --index 0 --policy supervised --seed 2731504
python scripts/workshop/design_pattern.py --index 0 --policy base
```

To make a fresh prediction, set `CHECKPOINTS` to the local checkpoint root and `MODEL` to the trusted model manifest digest. This custom example changes the shaft settings and the lowest positive load. No test table covers this exact request.

```sh
printf '%s\n' '{"span":81543,"axial":-5800,"register":2,"phase":1,"first":857}' > placement.json
python scripts/workshop/design_pattern.py --live --request placement.json \
  --checkpoints "$CHECKPOINTS" --model-sha256 "$MODEL"
```

Use thousandths of an Å for both absolute shaft settings, an integer register from 0 to 7 and a phase of 0 or 1 in 32nds of a pitch. The smallest load magnitude in pN nm must be an integer from 700 through 1,075. The [request validator](../src/atompile/whole_pattern.py) checks the allowed ranges. The player returns the surface codes, decimal row masks, logits for each cut and, for self-play, a separate tester choice. Check the balance and simulate a new drawing before using it.

The network sees the whole request followed by 17 markers with **no answers** between them. At each of the first sixteen positions the designer reads the four digit logits. At the last one the tester uses eight digit logits after subtracting the corresponding values from the base model in float32. Each selects the first maximum. Never merge the two adapters. The root adapter is the first seed's self-play designer. The other eleven live in the folders named by `architecture.json`.

For a new request, both stages use a batch of one. For `--live --index 0` the reader restores the surrounding group of 16 questions and the original four-row batches through the frozen layers. Floating-point scores can depend on batch layout. Reproduction of the scheduled run uses the original layout throughout.

## Check the adapters

The [exporter](../scripts/workshop/export_patterns.py) takes the completed model, proposal and data folders. Use `SEAL` for the approved choices digest, `DATA` for the dataset manifest and `ROOT` for the verified dataset. Work in a fresh output folder. After building, use the model digest reported by the exporter.

```sh
python scripts/workshop/export_patterns.py build --models "$MODELS" --predictions "$PROPOSALS" \
  --seal "$SEAL" --manifest "$DATA" --archive "$ROOT"
MODEL=$(python -c 'import json; print(json.load(open("reports/pattern-players-export.json"))["model"]["sha256"])')
python scripts/workshop/export_patterns.py audit --archive "$ROOT" \
  --model-sha256 "$MODEL" --checkpoints "$CHECKPOINTS"
python scripts/workshop/export_patterns.py audit --archive "$ROOT" \
  --model-sha256 "$MODEL" --checkpoints "$CHECKPOINTS" --verify
python scripts/workshop/pattern_replay.py --model-sha256 "$MODEL" \
  --checkpoints "$CHECKPOINTS" --record replay.json
python scripts/workshop/pattern_replay.py --model-sha256 "$MODEL" \
  --checkpoints "$CHECKPOINTS" --verify replay.json
```

The CPU audit restores training rewards from the data, checks the saved optimization traces and tests the factors in PEFT. It does not train a second time. The [GPU replay](../scripts/workshop/pattern_replay.py) recalculates the input to the last block, all evaluation logits and the first example. Exact checks apply to one software and hardware configuration.
