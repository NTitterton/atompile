# Play Whole Pattern on a CPU

One player specifies all sixteen teeth. The other picks the signed torque. Use the measured contact tables to try a drawing that the language model never proposed. Every permitted pattern is covered at each of the 96 fixed mountings. A new mounting needs a new simulation.

The [game](whole-pattern.md) and [reader](../src/atompile/pattern_tables.py) use one family of rigid gears. The challenge is to make the input reaction smooth as the machine turns. A low cost says nothing by itself about work delivered, starting from rest, wear or flexing under load.

## Try a round

For a completed local snapshot, set `ROOT` to the directory containing the manifest. Set `DATA` to the trusted SHA-256 of that manifest, obtained separately from the files. The build instructions below use a different variable for raw simulation inputs.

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
