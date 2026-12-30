# One more simulation. Which pair should get it?

Two single edits can interfere at a shared contact. If only one more simulation fits the budget, which pair of edits should a designer try?

Use the [same 115,570.736 Da pair](mixed-teeth.md#what-is-allowed-to-change) and swept envelope for every proposal in a request. Measure eight signed loads across a complete turn and minimize the worst squared torque error. Keep the lowest cost you can guarantee from the initial measurements. The extra trial can only displace that gear by **strictly** improving the worst cost.

This is a practice task on the [Tooth Combinations](tooth-combinations.md) measurements. Its training examples informed the design. The 480 test requests also appeared in [One Tooth](one-tooth.md). Their individual probes, the original model scores and the underlying contact tables are public. We froze the [new proposals](../reports/pair-trial-choices.json) before computing their grades. Reserve new installations for an independent benchmark.

## Where do the 432 choices come from?

Start from the register's draft and measure every single cut change, three per tooth. A drawing costs one query, regardless of the number of angular samples.

| Allowed drawing | Count | What can a designer know after 49 queries? |
| --- | ---: | --- |
| Unchanged draft | 1 | Measured |
| Change one tooth | 48 | Measured |
| Change two teeth at least four steps apart | 648 | Exact from the individual changes |
| Change two teeth one to three steps apart | 432 | Some share contacts. Spend the last query here. |

Count steps around the shorter part of the ring. As in [Distant Teeth](distant-teeth.md#how-could-single-measurements-reveal-a-pair), two distant edits cannot affect the same angle. Add the two single costs and subtract the draft cost **at each signed load**. Apply the balance rule to the finished drawing once. The best of the first 697 becomes the incumbent. Resolve equal worst costs by the smaller sum and then the smaller base-four drawing number.

The 50th query is a full drawing selected from the remaining 432. We precomputed the angle tables to train, check and score the players. The budget counts the information a competing designer receives, not the cost of constructing those tables. We separately calculate every possible outcome for the upper bound.

## How should the designer use its last query?

- **Additive** uses the same sum of single effects on a near pair. This time it is a prediction.
- **Nearest** adjusts the prediction for each load by the error of that calculation on a nearby training installation. Look up the same two physical cuts in the same register. Use [the existing distance rule](../src/atompile/whole_pattern.py) for shaft spacing, axial displacement and starting load.
- **Median** takes the middle error at each load separately across eligible installations. Use the closest load band at each one. Average the two middle values for even counts.

A training diagnostic leaves the whole installation out of both lookup methods. Seven other training installations have its register. At test time use all eight, adjusting for the doubled angular grid. Every method sees the same 49 observations on the current request. The two lookups also need access to prior interaction measurements.

## How much is one extra trial worth in training?

1,002 of the 1,024 incumbents were separated pairs. Across all requests, the mean worst cost of the starting incumbent was 32,089.30 (pN nm)². Only 501 requests admitted any strict improvement in the neighborhood. About 53% of nearby pairs had at least one error in the additive estimate.

| Choice | Better | Worse before fallback | Final cost | Mean gain | Available gain captured |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive | 411 | 613 | 32,032.85 | 56.46 | 73.2% |
| Nearest | 433 | 591 | 32,024.61 | 64.69 | 83.9% |
| Median | 287 | 737 | 32,043.66 | 45.64 | 59.2% |
| Best in hindsight | 501 | 523 | 32,012.22 | 77.08 | 100.0% |

Using the nearest installation gained **8.23** more than adding the measured changes. These are averages over all requests. Keeping the fallback matters. Even the best nearby pair was worse than the incumbent in 523 cases.

The [training check](../reports/pair-trial-training.json) covered 1,156,096 drawings with repeated requests counted separately. We summed the direct signed angular readings and independently used the four-tooth windows. Both traversals agreed on every cost. Of 2,367,684,608 angle and load readings, 20 hit the clipping rule, all on near pairs. No pose was missing and no drawing tripped the balance charge.

## Can GPT-OSS spend the query better?

The [rules](../configs/pair-trial.json) fix three training seeds. Feed GPT-OSS-120B a new prompt with the dimensions, register, loads, draft and alternative cuts in order of their single-edit mean cost. Show the best additive trial starting at each tooth and an approximate gain. The decoder also has every exact additive estimate.

For a start `i`, code `10 + 9d + 3a + b` sets tooth `i` to alternative `a` and tooth `(i + 1 + d) mod 16` to alternative `b`. Each index runs from 0 through 2. One distribution covers the 16 starts and 27 codes. Subtracting the untouched model logits leaves Additive as the initial policy. A second player chooses a challenging load.

After four supervised epochs predicting the best actual trial, compare two forks with six more epochs each. One uses uniform loads. In the other, the tester learns to minimize the improvement. A rejected proposal earns zero. For an accepted proposal with gain `g` in the worst cost, the hardest load pays `g` and an easier load can pay up to `1.5g`. Divide by 150 during training. Compute the exact expectation over all 3,456 pairs of actions.

The primary comparison is **self-play minus Additive** in final worst cost. Pair the differences on each request and average the three seeds before combining requests. A negative value favors the trained policy. Report comparisons with Nearest and Median too. These are rigid stationary measurements. The test cannot establish power delivery, durability or performance after deformation.

### How did the designers spend the trial during training?

On the 1,024 training requests, self-play recovered 61.62 (pN nm)² per request on average. That is about 80% of the gain available. Training with uniform loads recovered almost as much. Neither reached the nearest-installation rule, which could consult the other installations’ measurements.

| Method | Different from Additive | Improvements kept | Mean gain | Cost after fallback |
| --- | ---: | ---: | ---: | ---: |
| Additive | 0 | 411 | 56.46 | 32,032.85 |
| Supervised | 420.3 | 375 | 53.33 | 32,035.97 |
| Uniform loads | 468.7 | 396.3 | 61.55 | 32,027.76 |
| Self-play | 471 | 398 | 61.62 | 32,027.69 |

The [training record](../reports/pair-trial-fit.json) includes the individual runs. Counts are averages over three seeds. Self-play kept **fewer** changes than Additive but those changes saved more in total. The three self-play gains were 60.69, 62.29 and 61.87. Read the results on the other installations below.

## Did the extra trial beat the simple sum?

**No.** On the 480 test requests, self-play found 25 more improvements than Additive on average. Yet the improvements were smaller. When it succeeded, Additive gained **242.68** (pN nm)² on average. Self-play gained **210.60** per success. We would choose Additive for the largest reduction in average worst cost here.

Each column counts all requests, including the 156 where no trial could beat the incumbent. Best possible counts only strict improvements that realize all the gain available. Average the three runs for each learned policy. Costs are in (pN nm)².

| Method | Kept | Best possible | Mean cost after choice | Mean gain | Available gain captured |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keep the incumbent | 0 | 0 | 33,310.19 | 0 | 0% |
| Raw GPT-OSS scores | 4 | 0 | 33,309.58 | 0.60 | 0.4% |
| Nearest | 171 | 148 | 33,211.52 | 98.67 | 65.7% |
| Median | 239 | 183 | 33,202.92 | 107.27 | 71.4% |
| Supervised | 243.3 | 58.3 | 33,205.65 | 104.54 | 69.6% |
| Uniform loads | 265.3 | 33.7 | 33,193.55 | 116.64 | 77.7% |
| Self-play | 265 | 32.7 | 33,193.92 | 116.27 | 77.4% |
| **Additive** | **240** | **189** | **33,188.85** | **121.34** | **80.8%** |
| Best in hindsight | 324 | 324 | 33,160.04 | 150.15 | 100% |

Self-play minus Additive was **+5.07**. The three differences were +4.71, +4.51 and +6.00. Average the seeds first and self-play won on 51 requests, tied on 238 and lost on 191. Leaving out each of the four mounting offsets in turn gave differences between +3.90 and +6.03. These are sensitivity checks on related installations.

The lookup advantage in training disappeared. Self-play beat Nearest by 17.60 and Median by 9.00. It trailed uniform training by 0.37. The unmodified model with the additive prior made the same choices as Additive. Without fallback the average self-play trial cost was 33,345.91, worse than keeping the incumbent.

The [public choices](../reports/pair-trial-choices.json) preceded the [grades](../reports/pair-trial-results.json). Two traversals of 541,920 drawings agreed on 2,219,704,320 signed angular readings in aggregate. Ten readings clipped. No angle was missing, no drawing incurred a balance penalty and none of the accepted trials relied on a clipped reading.

### What did the opponent learn?

All three testers chose load 7 on every request when taking the most likely action. Among the 795 accepted trials across the three runs, that was the hardest load 362 times. **Reusing the hardest load on the incumbent would have been right 680 times.** The latter rule has the full measured cost vector available before the extra simulation. The language prompt summarizes the incumbent with one number and omits which load caused it.

This is a follow-up diagnostic on the same proposals. A tester wants to keep the designer’s bonus small. Replacing the learned tester’s most likely action with that simple rule lowered the mean extra reward from about 0.14 to 0.04 per request. This does not tell us how the designers would have trained against the rule. A future test should give both sides the signs and margins of the two most challenging loads and keep uniform training as a control.

Run in the repository with Python 3.10 or newer. Each integer cost sums 512 angles with torque in thousandths of a pN nm. Divide by 512,000,000 to convert it to the mean squared error. The training payoff halves the bonus and divides by 150.

```python
import gzip
import json
from pathlib import Path

root = Path("reports")
picks = json.loads((root / "pair-trial-choices.json").read_text())["picks"]
with gzip.open(root / "pair-trial-results.json.gz") as f:
    rows = json.load(f)

def hardest(cost):
    return cost.index(max(cost))

for player, attacks in picks["testers"].items():
    chosen = picks["words"][player.replace("tester-", "league-")]
    active, hits, bonus = 0, [0, 0], [0, 0]
    for row, word, guess in zip(rows, chosen, attacks, strict=True):
        rec = row["records"]
        old = next(x["cost"] for x in rec if x["index"] == row["incumbent"])
        new = next(x["cost"] for x in rec if x["drawing"] == word)
        gain = max(old) - max(new)
        if gain <= 0:
            continue
        active += 1
        for j, load in enumerate([guess, hardest(old)]):
            gap = max(new) - new[load]
            hits[j] += gap == 0
            bonus[j] += min(gain, gap)
    extra = [v / (2 * 512_000_000 * 150 * len(rows)) for v in bonus]
    print(player, active, hits, [round(x, 4) for x in extra])
```

## Rebuild the training cases

Use the [contact tables](combination-tables.md) and an empty file path in a scratch directory. Use `--record` first in a fresh experiment. The training file is a headerless array of 1,024 × 432 × 8 little-endian signed 64-bit integers in physical catalog order. The [reader](../src/atompile/pair_trial.py) provides the permutation into prompt order.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
script=scripts/workshop/pair_trial.py
python "$script" --root "$TABLES" --output "$WORK/trials.i64" --verify
```

[Try question 333](pair-tables.md) before reading scores on unseen placements. The two cuts proposed by the nearest-installation rule would each be available individually. The designer has to decide whether a shared contact makes the pair worth trying.

## Train and replay

Use the [GPU environment](../AGENTS.md#checks) for this stage. Supply the original GPT-OSS checkpoint directory as `CK`. Work with a fresh cache and model folder. The first token pass checks every legal answer at every marker for every training and test prompt. The test prompts use only the draft and single substitutions. Only training activations enter the fit.

The [token check](../reports/pair-trial-tokens.json) covered 373,440 training tokens and 175,008 test tokens. All 1,504 prompts used 364 to 366 tokens including the query markers. We checked 661,760 continuations against the complete rendered prefixes. Each legal code added one token.

The 27 candidate codes are fixed rows from the original vocabulary. At each marker we compute a score for each code without appending any preceding decision. Train only 331,776 adapter parameters in the last decoder block per player. Preserve both supervised forks and the last tester. Subtract the untouched scores computed on the same batch. A cost increase of 75 (pN nm)² in the additive prediction costs one point in the initial logits, up to a ten-point penalty.

Use `--record` for the ephemeral prefix, then `--verify` to check the cache. For new reports, record them once and keep the full files with the model. Existing published GPU times and memory observations refer to the original run. A fresh fit on another machine produces its own receipts.

```sh
prefix=scripts/workshop/pair_trial_queries.py
training=$(sha256sum reports/pair-trial-training.json | cut -d' ' -f1)
python "$prefix" tokens --checkpoints "$CK" --verify
tokens=$(sha256sum reports/pair-trial-tokens.json | cut -d' ' -f1)
set -- --checkpoints "$CK" --tokens "$tokens" --cache "$WORK/prefix"
python "$prefix" prefix "$@" --record
python "$prefix" prefix "$@" --verify
fit=scripts/workshop/pair_trial_fit.py
set -- --checkpoints "$CK" --tokens "$tokens" --labels "$WORK/trials.i64" \
  --training "$training" --output "$WORK/models"
python "$fit" "$@" --cache "$WORK/prefix" --fit
python "$fit" "$@" --record
python "$fit" "$@" --verify
```

The [CPU replay](../src/nanollm/workshop/pair_trial_audit.py) reconstructs the optimizer's objectives from the scores at each update. An equivalent way to compute the payoff at a load is to start with the actual improvement. Add half the gap between the trial's worst cost and its cost at that load, limiting this bonus to half the improvement. In particular, returning to the incumbent earns zero at all eight loads.

## Separate the choice from the outcome

The [choice script](../scripts/workshop/pair_trial_players.py) needs no test panels. Run the same release twice with fresh state. Match the bytes of each readout and compare two decoders. The raw score attachment has one lowercase hexadecimal string per model, encoding row-major little-endian float32 values. Each of 480 rows has 440 scores for the untouched head, 432 for a designer and eight for a tester. Use [the NumPy decoder](../src/atompile/pair_moves.py) to unpack these scores.

```sh
play=scripts/workshop/pair_trial_players.py
model=$(sha256sum reports/pair-trial-fit.json | cut -d' ' -f1)
set -- --checkpoints "$CK" --fit "$model"
python "$play" "$@" --play --models "$WORK/models" --output "$WORK/first"
python "$play" "$@" --play --models "$WORK/models" --output "$WORK/second"
set -- "$@" --output "$WORK/first" --repeat "$WORK/second" --labels "$WORK/trials.i64"
python "$play" "$@" --record
python "$play" "$@" --verify
```

Publish the choices before opening the outcome tables. Then check every signed reading, including all the unsuccessful trials. The second traversal reverses installation, angular phase, band and physical word order. The last command checks the summary from the saved observations and selected responses.

```sh
script=scripts/workshop/pair_trial_results.py
choices=$(sha256sum reports/pair-trial-choices.json | cut -d' ' -f1)
set -- --choices "$choices" --labels "$WORK/trials.i64"
python "$script" "$@" --root "$TABLES" --record
python "$script" "$@" --root "$TABLES" --verify
python "$script" "$@" --verify
```
