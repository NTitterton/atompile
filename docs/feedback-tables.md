# Can a load label change the trial?

Each question in [Load Feedback](load-feedback.md) has two versions. One says how good the incumbent gear is. The other also names its two hardest loads and the gap between them. The designer spends one simulation on two nearby tooth cuts and the tester names one of eight loads. Even a correct load prediction can earn the tester nothing when the proposed edit loses and we keep the incumbent.

## Compare the prompts

The [reader](../src/atompile/feedback_tables.py) uses the [AtomPile reader dependencies](data.md#install-just-the-reader). The example below uses the training case from [Pair Trial](pair-tables.md#propose-a-change). It works with the archive built below. The new test trials are withheld until all designer and tester choices are public.

```python
from pathlib import Path
import json
from atompile import feedback_tables as t

sha = json.loads(Path("reports/load-feedback-dataset.json").read_bytes())["sha256"]
db = t.evidence(sha256=sha)
blocked = t.prior.source.w.exclusions(db)
probe = t.observe(db, "train", 333, blocked)
row = t.question("train", 333, probe, blocked)
print(row["prompt"])
print(row["informed"].splitlines()[2])
```

The installation, probe and trial budget stay fixed across the two prompts. To enter one trial, compare predicted costs using only the draft, singles and excluded combinations.

```python
prediction, _ = t.g.guess(probe, blocked)
ids = t.K + t.g.order(probe)[1]
action = t.g.choose(prediction[ids], t.g.catalog(probe.draft)[ids])
print(action, t.prior.submit(probe, action))
load = row["cost"].index(max(row["cost"]))

game = t.trial(db, "train", 333, blocked)
print(game.baseline, game.play(action, load))
```

This yields action 280 and `1311111133321300`. The incumbent rejects it. The training games deliberately match [Pair Trial](pair-trial.md). Keep all repeats together in any split. The new test set groups 15 overlapping load bands under each mounting.

## Which files may a player read?

| Table | Rows | Use |
| --- | ---: | --- |
| `games` | 1,024 train and 960 test | Both prompts, original physical draft, mounting, loads, 49 observations and the incumbent |
| `rotors`, `edits`, `layouts`, `excluded` | 3, 224, 61 and 17,619 | Geometry, cuts, site placement and balance exclusions |
| `trials` | 442,368 train and 414,720 test | Both the additive estimate and measured costs of each possible trial |
| `checks` | One per game | Exceptional readings on the 697 known drawings and a checksum over all 1,129 drawings |
| `panels` | 32,768 test | Signed local contacts across 64 installations, two phases and 256 angles |
| `decisions` | 48,000 test | Raw scores and choices of the base model and all 24 adapters on each prompt |

For a blind design use only the game row, geometry and training examples. Hold back `trials/test`, `checks/test`, all panels, decisions and result records. The tester sees the same input as the designer. It chooses the load before seeing the extra trial.

For each requested load the stored integer cost divided by `probe.denom` gives mean squared torque error in (pN nm)² including penalties. Material is constant. The action is a number from 0 to 431 in the order of the prompt. Decode it as `27 * start + code - 10`. The [training rule](pair-trial.md) uses the same payoff and fallback here.

## Check the angle measurements

The `phase` column is 1 or 3. For angle index `j` the input angle is `(4*j + phase)/64` driver pitches. Each row covers all local patterns of the listed teeth. Read the digits from the 16-cut word in ascending tooth order as a base-four number. That index selects a block of 36 signed readings for the 18 positive and negative load pairs in `t.api.LOADS`. The last listed tooth changes fastest.

```python
panels = [t.panel(db, 0, phase) for phase in t.api.PHASES]
first = t.observe(db, "test", 0, blocked)
observations = t.api.observe(panels, first.draft)
assert first.pack() == observations[0].pack()
print(panels[0].info())
```

The [cost routine](../src/atompile/pattern_costs.py) clips readings at ±3,000 pN nm, substitutes a magnitude of 6,000 for an unavailable angle and adds a separate balance penalty. Check for a stop code before dividing by 1,000 ticks per pN nm. The [archive audit](../src/nanollm/workshop/feedback_archive.py) reconstructs every local table and recovers the full panel of trials a second time with the drawings in reverse order.

## Read a model choice

Each `view` has a 440-score base row, 18 rows of 432 designer scores and six rows of eight tester scores per request. The base row names the action from its **raw** scores. Subtract those same-prompt base scores from adapted scores before adding the trial prior or scoring the tester. Subtracting the base from itself and adding the prior recovers Additive. Use `t.replay(db)` to recover all choices, payoffs and comparisons from the tables on CPU.

## Build the tables

Use the [previous training snapshot](pair-tables.md#propose-a-change), the [repeated angular grids and both score passes](load-feedback.md#repeat-the-stationary-measurements) and the complete published score records. The build command needs an empty destination and no prior release receipt. Run the audit with `--verify` to check a published copy.

```sh
job=scripts/workshop/pack_feedback.py
python "$job" build --training artifacts/experiments/pair-trial \
  --companion 511f9ef96db287400a16a81e5b905d366fcbf85869695f0edcce8fd7ae8de6dd \
  --root "$WORK/load-feedback" \
  --predictions "$WORK/load-feedback-play-1" "$WORK/load-feedback-play-2"
pin=$(sha256sum artifacts/experiments/load-feedback/manifest.json | cut -d' ' -f1)
python "$job" audit --sha256 "$pin"
```
