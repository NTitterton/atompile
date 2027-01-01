# Cut Walk

**How much can a designer improve a gear in three changes if each change has to preserve its mass?** Start with a wheel that has already been tested under eight loads. Put back one path of atoms and cut another. Test the new wheel. Use the result to decide what to do next.

[Exercise](../examples/benchmark/cut_walk.py) · [Registered comparison](../configs/cut-walk.json) · [Physical drawings](all-cuts.md#rebuild-a-balanced-drawing) · [Load predictions](eight-signs.md)

## Play on one wheel

[Save Cut Walk](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/cut-walk.html) as `cut-walk.html` and open it in a browser. The [standalone exercise](../examples/benchmark/cut-walk.html) uses the eight spring estimates only. It includes no measured outcomes or learned policy scores. You can play offline.

Can you bring six estimates into the target band while staying under 122,000 Da? Start on `02·05·10·19`. A button such as **05 → 11** restores the carbon path numbered 05 and removes 11. Preview as many choices as you want. Rotate the gear by dragging, or focus it and use the arrow keys. Press Home to reset the view. Compare with **Show current**. Only **Make swap** commits your decision.

<details>
<summary>See a route and a shortcut</summary>

| Move | Removed paths | Spring estimates in range |
| --- | --- | ---: |
| Start | 02, 05, 10, 19 | 0 |
| Restore 05, cut 11 | 02, 10, 11, 19 | 4 |
| Restore 02, cut 08 | 08, 10, 11, 19 | 5 |
| Restore 11, cut 18 | 08, 10, 18, 19 | 6 |

Alternatively restore 05 and cut 18 on the first turn. You get six immediately. Even if you make a worse swap next, you keep the best individual wheel. Each of these pairs weighs 121,998.151 Da. The estimate ignores damage and whether the gear returns when unloaded. The recorded test can give a different answer.

</details>

The diagram below the gear shows all allowed exchanges at that mass. Each group is laid out separately. A shorter line does not mean a smaller physical change. The atomic view uses the [gallery drawings](gallery-cuts.md) rounded to 0.01 Å. Use the [recipe](all-cuts.md#rebuild-a-balanced-drawing) for the original coordinates. **Save this path** exports one JSON line that the host can combine with 195 others. Practicing on this page does not create a blind benchmark submission.

To verify the [build receipt](../reports/cut-atlas.json), run the first command from the root with the project dependencies. The optional second check uses Playwright with Chromium installed. It runs a game from each starting wheel and submits all 196 exports to the Python grader.

```sh
PYTHONPATH=.:src python scripts/workshop/cut_atlas.py
PYTHONPATH=.:src python scripts/check_cut_walk.py
```

## Replay the same route with measured tests

[Save the recorded edition](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/cut-walk-measured.html) or open [the measured page](../examples/benchmark/cut-walk-measured.html). It uses exactly the same 196 wheels and 1,027 possible swaps. You still see a spring prediction in the preview. **Test swap** reveals all eight outcomes of the saved force tests, including whether the wheel recovered.

Try the route above. The starting wheel passes two loads. Restoring 05 and cutting 11 gets six passes immediately, two more than the estimate suggested. The next two steps also pass six. Use the comparison at the finish to check your best wheel against the recorded players, a random walk and the best result reachable from this start.

This page contains the answer key. Give an external player only the current observation from the [host script](#give-another-model-a-turn). To verify the [recorded edition](../reports/cut-atlas-measured.json) use the published comparison digest.

```sh
export PYTHONPATH=.:src
page=examples/benchmark/cut-walk-measured.html
python scripts/workshop/cut_atlas.py --grade 32e5ba2441040f3e5c109d719a5b9d884fd70917249419bb362bbadbe9331632 \
    --page "$page" --receipt reports/cut-atlas-measured.json
python scripts/check_cut_walk.py --page "$page" --sha256 ff0055e2c3567d4c9ad075f59d992fa5b063c232766f88ec310dc7ff76640263
```

## Why the starting wheel matters

This task uses the same 196 new drawings as Eight Signs. The 11 previously measured nominations stay out, even as possible intermediate steps. A move must reach another balanced drawing in the same mass class. You may swap only one cut at a time and cannot visit a drawing twice in an episode.

| Cuts in the wheel | Pair mass in Da | Starts | Possible exchanges¹ | Connected groups | Maximal paths |
| --- | ---: | ---: | ---: | --- | ---: |
| One | 122,196.375 | 5 | 10 | 5 | 120 |
| Two | 122,098.271 | 35 | 223 | 35 | 63,428 |
| Three | 122,000.167 | 77 | 513 | 77 | 162,524 |
| Four | 121,998.151 | 79 | 281 | 34, 33 and 12 | 23,394 |

¹ Each exchange can be made in either direction. Count the pair of drawings once.

The [drawing graph](../reports/cut-walk-plan.json) has 1,027 exchanges. For the three heavier classes, every other wheel in the class can be reached from any start within three changes. For the lightest class, the starting drawing determines which of three groups is accessible. Even an unlimited number of these swaps cannot cross between groups.

Two of the 249,466 paths run out of options after the second change. For instance, try `four-06-09-17-18`, then `four-06-11-17-18`, then `four-06-09-11-17`. Both neighbors of the last wheel have already been tested. Stop and use the best score so far. Otherwise make all three exchanges, even if the first result was good.

## What counts

Each drawing faces [eight separate static loads](all-cuts.md#what-constitutes-a-solution) at 1,070 pN nm. A sign passes if the wheel settles without damage, twists between 20 and 40 millidegrees inclusive in the intended direction and returns on release. A stopped or inconclusive result earns zero. Use the largest number of passes achieved on **one wheel** along the path, including the start. Passing different tests on different wheels cannot produce a complete score.

The primary comparison is the average difference in the best signed count, **league with feedback minus league without feedback**, over the 79 lightest starting drawings. A positive value favors feedback. We show every start including those that cannot improve. Secondary comparisons count new complete passes, gains, losses and ties, and compare against other models with the same feedback.

The experiment reuses the force results for a drawing whenever it appears. Starting wheels and paths overlap. We can compare every start in this finite collection. We cannot treat 249,466 routes as independent trials or infer performance after fabrication.

## What can a measurement teach a designer?

The [policies](../src/atompile/cut_policies.py) begin with the same probability forecasts for each sign under each method. The static version chooses the legal neighbor with the largest sum of its eight probabilities. The feedback version uses the observations in this episode. It never sees the results of an unvisited drawing.

For each sign, take the estimated distance to the nearer edge of the allowed twist band. Count that margin as negative outside the band. A sign with an estimate of 38 millidegrees has a margin of 2. With a forecast of 60% and no observations its score is 0.60.

- A pass on the same sign at a margin of 1 counts as one success. The candidate looked at least as favorable. The score becomes (0.60 + 1) / 2 = 0.80.
- A failure on that sign at a margin of 3 counts as one failure. Even the more favorable drawing failed. With both observations the score becomes (0.60 + 1) / 3, about 0.53.
- A pass at 3 or a failure at 1 adds nothing. It tells us less about this particular comparison.

This heuristic can go wrong. The springs approximate angular response and cannot reliably predict damage or recovery. We apply exactly the same rule to the unmodified GPT-OSS model, supervised, fixed-opponent and self-play forecasters, the spring model with a smooth band and the fitted logistic model. We use the published 11-decimal probabilities, then integer arithmetic for all comparisons. Ties go to the first drawing name in alphabetical order. No weights change during an episode.

Four more strategies follow the original geometry prior, the original self-play ranking, the original spring ranking or the smallest estimated peak deflection. The exact uniform control chooses each available move with equal probability. This gives different probabilities to paths with different numbers of choices. For an upper bound we also find the best wheel reachable from each start if all the outcomes were known.

### Can the first report change the first move?

With the [forecasts frozen](../reports/cut-walk-forecasts.json), give the self-play policy every possible sequence of eight pass bits at the starting wheel. There are 256 sequences. We can do this exercise before reading any new measurements. A single possible response here means the player picks the same neighbor for every possible report.

| Cuts | Starting wheels | Same first move for all reports | Two possible moves | Three | Four |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 2 | 2 | 1 | 0 |
| 2 | 35 | 18 | 11 | 3 | 3 |
| 3 | 77 | 43 | 26 | 8 | 0 |
| 4 | 79 | 53 | 24 | 2 | 0 |

On the lightest wheels the first choice can change on **26 of 79 starts**. The static and updating versions choose differently on 2,654 of the 20,224 hypothetical reports. These reports need not be equally likely or even physically possible. Later measurements can still change the second and third moves.

Try one starting position with `PYTHONPATH=.:src` from the repository root.

```python
from collections import Counter
from itertools import product
from examples.benchmark import cut_walk
from atompile import cut_policies

board = cut_walk.catalog()
tables = cut_walk.read("cut-walk-forecasts", "1cbedd264d8f1529e3c4e29094f8f5cad6e5f473dece849e9fa7d2cf4330a1e4")
name = "four-02-05-10-19"
counts = Counter()
for report in product("01", repeat=8):
    turn = cut_walk.turn(board, [name], ["".join(report)])
    counts[cut_policies.choose(tables, "league-feedback", turn)] += 1
print(counts)
```

The example chooses `four-02-10-18-19` for all 256 reports. Set `name` to `"four-04-08-10-15"` to see three possible next wheels. The player replaces path 8 with path 3 on 191 reports, 15 with 16 on 52, and 8 with 12 on 13.

## Did feedback help?

**One extra signed pass across 79 starting wheels.** Following the [three swaps](../reports/cut-walk.json.gz) from each four-cut start, the self-play forecaster with feedback scored higher on three, lower on two and tied on 74. The net gain was **1/79 of a pass per start**. None of the 79 drawings could pass all eight loads, even with a perfect choice of moves.

The [results](../reports/cut-walk.json) give each start credit for its best drawing so far. Each column below sums those scores over the same 79 episodes. The method in the first row follows the original ranking of whole drawings. The forecasters instead predict each of the eight load results separately.

| How to pick the next wheel | Start | First swap | Second | Third | Starts improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original geometry prior | 384 | 425 | 440 | 448 | 39 |
| Original self-play ranking | 384 | 427 | 439 | 447 | 39 |
| Spring ranking | 384 | 431 | 439 | 439 | 31 |
| Logistic forecast with feedback | 384 | 429 | 433 | 436 | 27 |
| Self-play forecast with feedback | 384 | 428 | 431 | 433 | 24 |
| Self-play forecast without feedback | 384 | 429 | 431 | 432 | 24 |
| Base GPT-OSS with feedback | 384 | 421 | 428 | 432 | 26 |

A uniform random choice at each turn averages 423.786 at the end. The best reachable total is 462. Only 43 of the 79 starting wheels could improve. The geometry prior did best among the 16 submitted policies.

### Follow a gain and a loss

On `02·03·04·10` the self-play forecaster starts with five passes. With feedback, it chooses `03·04·10·15`, then `04·08·10·15` and finally `04·08·10·16`. Only the last wheel reaches six. Without feedback the path scores 5, 2, 5 and 5.

Starting instead from `02·06·09·18`, feedback gives four passes on each of the four drawings. Ignoring the measurements finds a five on the first swap. The [archived routes](../reports/cut-walk.json.gz) include both choices from every start.

At the three heavier masses, adding feedback to self-play left the best score unchanged on every start. Both versions reached the [only passing one-cut wheel](all-cuts.md#which-cuts-worked) in all five one-cut episodes. That is one physical solution visited five times.

## Give another model a turn

From the checkout, use Python 3.11 or later and the standard library. The [exercise](../examples/benchmark/cut_walk.py) works with the released wheel or zipapp on `PYTHONPATH`. It needs the reports in the source tree.

```sh
export PYTHONPATH=src
walk=examples/benchmark/cut_walk.py
python "$walk" catalog my-drawings
python "$walk" observe one-02 --bits 01010000
```

That bit string is synthetic. The response gives a history, the number of exchanges left and the legal actions. Each action names a gear, a cut to restore, a path to remove and the eight spring estimates in microdegrees. To continue with synthetic observations, append the selected gear and the new bits.

```sh
python "$walk" observe one-02 one-03 --bits 01010000 01011100
```

The order is `04+ 04- 15+ 15- 26+ 26- 37+ 37-`. Send only the current response to the contestant and ask for one name from `actions`. Start with an empty model context for each request. Disallow cross-episode memory, tools and access to the score files. Every new drawing can also be a starting wheel in another episode. Giving a player all the initial observations at once would give away the answers.

Set `FORCES` to the recorded SHA-256 of the [force results](all-cuts.md). The host can use `--forces "$FORCES"` instead of `--bits ...`. Keep the force file with the host. The player can also be a Python callable. `play(board, answers, start, actor)` passes the observations to `actor` one at a time.

```sh
FORCES=59e88c6360b86823d1dd6e85469ad1f6e3185f42576174484c4f19f9cdb12a41
python "$walk" example --forces "$FORCES" peak.jsonl
python "$walk" score --forces "$FORCES" peak.jsonl
```

Submit one JSON line per starting drawing. For example, this is one of the two allowed two-move paths.

```json
{"start":"four-06-09-17-18","moves":["four-06-11-17-18","four-06-09-11-17"]}
```

The grader rejects repeated starts, unavailable moves, early stopping with moves left and incomplete submissions. The four `by_budget` totals count the best scores after one through four measurements. Divide a total by `episodes` to get signed passes per episode at that budget.

## Reproduce the registered comparison

Use the project environment. The graph and code were fixed before reading any of the new force results. The six probability tables and three rankings were also published before scoring.

```sh
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=scripts/workshop/cut_walk.py
plan=f8cafa74473dc7f8e003aafee922adb37f9d85337e71c62bce20df94b16b43ca
PICKS=c926c6e1cfcf9a0754d6760310472eb1bcee1f7c38a9077e706b009d42f50c92
FORECASTS=1cbedd264d8f1529e3c4e29094f8f5cad6e5f473dece849e9fa7d2cf4330a1e4
FORCES=59e88c6360b86823d1dd6e85469ad1f6e3185f42576174484c4f19f9cdb12a41
python "$study" plan
python "$study" forecast --plan "$plan" --predictions "$PICKS"
python "$study" grade --plan "$plan" --predictions "$PICKS" \
    --forecasts "$FORECASTS" --forces "$FORCES" --export my-paths
```

`PICKS` names the Eight Signs prediction digest. `FORECASTS` is the digest produced by the forecast stage. Add `--write` for first creation in a fresh tree without the corresponding record. Use `--export` only on a verification pass. Verification reverses the order of players and starting wheels, recomputes the exact random baseline and checks each submission against the public grader. The repeated scoring uses the same load measurements.
