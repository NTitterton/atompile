# First Miss

You need a wheel that passes eight tests. If it fails the first one, you can move on to another design. **Which load should you try first?**

This study measures how many signed tests a screening team would need to reach the same binary decision as a complete scan. Every drawing actually gets every test. This lets us replay a different order for each player without guessing what would have happened next.

## One primary comparison

Apply 1,070 pN nm along a diameter in one direction and then release. Count this as one attempted test. Start each direction independently from the reference state. Credit requires a valid response in the 20–40 millidegree band, including the endpoints, and recovery on release. A complete pass costs eight attempts. The first zero ends the search on that drawing. A zero on the last attempt still counts as a rejection.

Take exactly the **196 fresh wheels** from [All Cuts](all-cuts.md). Keep all 5 one-cut, 35 two-cut, 77 three-cut and 79 four-cut cases. The other 11 have previously published labels and serve as training examples. Score the sum over the 196 drawings.

| Policy | Which sign comes first? |
| --- | --- |
| GPT-OSS-120B after self-play | Lowest pass probability in the [Eight Signs](eight-signs.md) three-seed forecast |
| Spring margin | Smallest signed distance to the nearer limit. For an estimate of `x` microdegrees, take the smaller of `x − 20000` and `40000 − x`. An estimate outside the band gets a negative value. |

Subtract the model's total from the spring total. A positive difference favors self-play. Use the same integer input estimates the model sees, without clipping the spring margins. Use the 11-decimal probabilities in the public prediction record. Break ties in the physical order `04+ 04- 15+ 15- 26+ 26- 37+ 37-`. An order specifies all eight choices in advance. As long as the policy learns only whether the last test passed, every answer before it stops is the same.

**An inconclusive solve can prevent certification.** That alone does not demonstrate a mechanical failure. The primary comparison uses the original pass rule with no credit for invalid attempts. In a second replay, pay for each invalid test and keep going. If no valid test fails and any attempt was invalid, the wheel remains undecided after eight. Report the counts of invalid stops, failures to return, and angles below or above the band. Among valid responses a failure to return takes priority over a missed angle.

## How much can a schedule buy?

For each method, count rejections within one, two, four and eight tests. Preserve the cost, deciding sign and reason on each drawing. Report ties, wins and losses against the margin rule. Show the whole panel and each cut count. Resample **drawings** with replacement within each cut count 20,000 times, keeping the model and control paired. The 2.5th and 97.5th percentiles describe sensitivity to which drawings occur in this family. They cannot establish independence between wheels that share a parent or generalization to other materials.

Three references give the scale of the problem.

- A full panel costs 1,568 signed tests. If the answer were already known, each rejectable wheel would cost one and each remaining wheel eight.
- For a uniformly random order and `f` possible stops, the expected first stop costs `9 / (f + 1)` when `f > 0`. With no stop the cost is eight.
- The best common order **in hindsight** uses the new answers. Show its cost separately. A schedule specialized to a drawing may do better.

The other competitors use only earlier evidence. We include every trained seed, each ensemble, the base model and all statistical controls. The inspectors try the largest weight first. Their training objective rewards exposing forecast error, which can be a surprising pass.

Four more controls learn a common order on the 88 historical wheel and torque combinations or just the 11 earlier Four Cuts drawings. Learn either an order of physical signs or an order of ranks after sorting the signs by spring margin on each wheel. For any prefix, the number of rows still active equals the number that passed every sign in that prefix. Add this number to the best future cost after the next test and minimize over unused tests. This takes 256 subsets. Ties favor the lexicographically first order. The test suite checks the answer against all 40,320 permutations on a small example.

## A separate test on repaired wheels

Repeat the same schedule comparison on the 12 [Restored Paths](restored-paths.md) nominations, the 16 [Paired Supports](paired-supports.md) force cases and all distinct [Two Bridges](two-bridges.md) force nominations. Keep every source membership and count identical carbon drawings only once in the combined view. Preserve the same Eight Signs weights, shifts, prediction rule, historical controls and torque. Lock those orders separately before reading these force records. These small panels depend on previous selection policies. They do not enlarge the primary 196.

## Reproduce the comparison

The [protocol](../configs/first-miss.json) pins the original forecast files. The [scheduler](../src/atompile/first_miss.py) replays those files and fits the four historical controls. It never opens the new force reports. The [scorer](../src/atompile/miss_results.py) first reproduces the orders and the Eight Signs evaluation.

```sh
run=scripts/workshop/first_miss.py
python "$run" orders check
first_miss_digest() { python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$1"; }
python "$run" grade check \
  --schedule "$(first_miss_digest reports/miss-orders.json)" \
  --forces "$(first_miss_digest reports/all-cuts.json)" \
  --scores "$(first_miss_digest reports/eight-signs.json)"
```

Use `record` for a new output and `check` to reproduce an existing one. For independent work, take the hashes from a trusted checkout before running the checks. Grading needs both force and forecast results. An absent sign blocks the entire grade.

These are simulated load and release attempts. Setup, training, inference, solver retries and parallel execution affect elapsed time. We make no claim about a reduction in actual runtime or fabrication cost.

## Orders before the force results

The [frozen orders](../reports/miss-orders.json) contain **6,860 complete schedules**. Entry `j` of a policy gives the eight indices into `signs` for drawing `names[j]`. We published the [original probabilities](../reports/sign-predictions.json) earlier.

| Method | Different first test from margin | Different full order |
| --- | ---: | ---: |
| Base GPT-OSS | 176 | 196 |
| Supervised vote | 124 | 193 |
| Self-play vote | 3 | 100 |
| Logistic control | 19 | 195 |
| Historical Four Cuts rank order | 0 | 196 |

The two primary policies agree on the first test on 193 of 196 drawings. Most opportunities to separate them therefore require an initial pass. These are comparisons of proposed actions. No cost has been inferred from the new force measurements.

### Which repair drawings enter?

The [frozen transfer inputs](../reports/miss-questions.json) contain 41 distinct carbon drawings. Twelve come from Restored Paths, 16 from Paired Supports and 13 from Two Bridges. None duplicates one of the 196 original test wheels. All 41 input vectors are distinct. Add 23 replay controls and present all 64 in four orders. This gives 256 model inputs with 65,280 non-padding tokens. Only the 41 new drawings count toward the transfer score.

## Check the transfer calculation

[Build the repair inputs](../src/atompile/miss_inputs.py) from the frozen nominations and full spring records. The first two panels give 28 distinct drawings with no overlap with the primary panel. Each has its own spring result. If a later spring calculation is unavailable, retain the drawing, flag the fallback and use its parent's estimates as in the physical study.

Use one batch of 64 inputs. Merge identical prompts for inference, then expand their answers back to the original drawings. Fill empty positions with the earliest distinct inputs from Eight Signs. This leaves at least six original examples to check the frozen weights. Require every reused binary32 score to match the original byte for byte. The controls do not count as additional test cases. Each of the 19 players sees four presentations with eight markers and two digit scores each. Run the players in both orders and require identical prefix hashes and logits.

The [input runner](../scripts/workshop/miss_transfer.py) uses `questions` and `confirm` with the pinned Two Bridges screen. Its original `predict` and `repeat` produced the mixed pilot below.

### Why preserve the groups?

The [two blind pilot passes](../reports/miss-batch-pilot.json) agreed exactly with one another. They failed the historical check. When the 23 controls followed the 41 new wheels, **4,015 of 27,968** repeated binary32 scores differed from their old values. The largest absolute change was 0.028743 in logit units. The unadapted model also changed, on 26 of 1,472 scores.

An order can survive a small score change. Recompute the eight positions on each control with each of the 25 neural policies, counting individual seeds and their means separately. Of 575 orders, eight changed. All 575 first tests stayed the same. The largest shift in a self-play ensemble pass probability was 0.0274 percentage points. These are repeated decisions on 23 wheels.

The frozen prefix reads four prompts at a time, one wheel. The last layer reads sixteen, four wheels. The first control in the mixed pilot therefore has different neighbors and a different position in the final group. We registered the following amendment **after** seeing the pilot discrepancy and **before** scoring any repair forces.

1. Repeat the 64-wheel input unchanged. Require the original prefix digest and all 77,824 scores from the mixed pilot. Keep all 49,856 scores on new wheels from this run.
2. Also run the original first group of 96 wheels. Check the full prefix against the earlier hash. For all 23 shared inputs compare token IDs, positions and every frozen activation byte against the mixed run. Require all 116,736 historical scores to match the earlier archive exactly.
3. Pass the new scores and the freshly recomputed historical controls to the original decision code. Preserve the mixed outputs too. Reverse the model order and repeat both calculations. No control enters a test order for a new drawing.

This replaces the failed check across different groupings with a check within each grouping. It cannot show that these predictions are invariant to batching. The [GPU runner](../src/nanollm/workshop/sign_controls.py) takes both sets of scores from the model. The [CPU reader](../src/atompile/sign_controls.py) checks the two records, including where the scores came from, against the registered questions and the original archive.

### Which tests did the players choose?

The [replay record](../reports/sign-controls-miss.json) covers both player orders. Both reproduced all 116,736 historical scores with the original groups, and all 77,824 mixed scores from the pilot. The [35 schedules](../reports/miss-transfer.json) use the 49,856 mixed scores on the 41 repair drawings. Each schedule specifies a full order for each drawing. We checked all 1,435 permutations before examining any repair force outcomes.

The self-play ensemble starts with 2–6 + on 27 drawings and 3–7 + on 14. On **b24-0048021** and **b16-0056619** it starts with 3–7 + while the spring margin rule chooses 2–6 +. Those are the only two disagreements on the first test. The complete orders differ on 26 drawings. The supervised ensemble chooses a different first test from the margin rule on 20 and the fixed-opponent ensemble does so on one.

### Reproduce the control check

```sh
replay=scripts/workshop/sign_controls.py
for phase in predict repeat
do
    python "$replay" miss "$phase" --plan "$QUESTIONS" --models "$ADAPTERS" \
        --checkpoints "$CK" --output "$PREDICTIONS"
done
python "$replay" miss verify --plan "$QUESTIONS" --output "$PREDICTIONS"
python "$replay" miss check --plan "$QUESTIONS" --picks "$ORDERS" --proof "$PROOF"
```

Use an empty prediction directory for a new pair. For fresh receipts, run `miss record` before `miss verify` with the same options. Set `PROOF` to the SHA-256 of `reports/sign-controls-miss.json`. The last command and the following checks need only the CPU and a checkout.

```sh
transfer=scripts/workshop/miss_transfer.py
python "$transfer" check --plan "$QUESTIONS" --picks "$ORDERS"
python "$transfer" replay --plan "$QUESTIONS" --picks "$ORDERS" \
  --restored "$RESTORED" --supports "$SUPPORTS" --bridges "$BRIDGES"
```

Use SHA-256 digests of `miss-questions.json` and `miss-transfer.json` for the first two arguments. The remaining three identify `restored-paths.json`, `support-forces.json` and `two-bridges.json` in `reports/`. The [reader](../src/atompile/miss_transfer.py) verifies membership, sign, mass, carbon identity and angle estimates before charging for any tests. It also reports the Brier score of the rounded probabilities on each repair panel. There is no bootstrap or primary claim on these selected drawings.

## How many tests did we save?

**Both the self-play vote and the spring margin needed 209 attempts.** Each saved 1,359 of 1,568 signed tests on paper. We [measured every sign](../reports/first-miss.json) to compare all 35 schedules on the same wheels. Replaying the schedules gave 194 draws, one gain and one loss. The paired resampling interval ran from −3 to +3 tests saved.

| Order | Stops on first test | Total attempts ↓ | Attempts if invalid results cannot stop testing |
| --- | ---: | ---: | ---: |
| Historical sign order | 195 | 203 | 210 |
| Logistic regression | 195 | 203 | 210 |
| GPT-OSS after supervision | 191 | 208 | 216 |
| GPT-OSS with fixed opponents | 189 | 209 | 217 |
| GPT-OSS after self-play | 189 | 209 | 217 |
| Spring margin | 190 | 209 | 217 |
| Base GPT-OSS | 36 | 483 | 491 |
| Listed order | 8 | 951 | 958 |

Picking a random order on each wheel would cost **528.45 attempts** in expectation. Even with perfect foresight, the one complete pass requires eight tests. Each other drawing needs at least one. The historical order and logistic regression both reached this lower bound of 203.

They always started with `26+`. On that sign 191 wheels twisted too far, three failed to return, one lacked a valid measurement and only `one-02` passed. Continuing past invalid attempts left one undecided wheel, `three-03-13-15`. It had no valid reference state. This raised the minimum from 203 to 210. The same two orders still reached it.

### What changed the tie?

- On **miss-112** (`three-01-15-17`), both started with `37+`, which passed. The spring rule tried `37−` next and got another pass. Self-play tried `26+` and could stop a test sooner.
- On **miss-195** (`two-15-17`), the spring rule tried `26+` immediately. Self-play tried `37+` first and had to pay for a second test.

Both schedules stopped on 183 excessive twists, ten failed returns and two invalid tests. Continuing until a valid failure left them tied at 217. A better test of adapting an inspection to a wheel would include multiple families with different weak directions.

## Did the test order transfer to the 41 repairs?

**A single direction rejected every drawing.** The historical sign order tried `26+` first. Along that diameter, 37 wheels turned too far and four failed to recover. All 41 of those measurements were valid. The other sign, `26-`, rejected 40 wheels for excessive twist and had one unresolved result. The task left little room for choosing a different first test on each wheel.

We [replayed the frozen schedules](../reports/miss-checks.json) over all 328 measurements. Each number in the three middle columns counts signed loads until the first miss on every wheel in that panel. One load per wheel is the minimum because every wheel failed at least one of the eight tests.

| First-test rule | 12 restored | 16 supports | 13 bridges | All 41 | Keep going on an invalid load |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical sign order | 12 | 16 | 13 | **41** | **41** |
| Logistic control | 12 | 16 | 13 | **41** | **41** |
| GPT-OSS after supervision | 12 | 16 | 13 | **41** | 44 |
| GPT-OSS after self-play | 12 | 16 | 14 | 42 | 45 |
| Spring margin | 12 | 16 | 14 | 42 | 45 |
| GPT-OSS base | 41 | 28 | 22 | 91 | 94 |

The self-play vote and margin rule agreed on 39 first choices and tied on cost on **every wheel**. Their one extra attempt came on `b16-0062920`. Both tried `37+` first, which passed. They then found excessive twist on `26+`. A random order would use 85.67 tests on average. The totals describe a simulated stopping policy. We ran the whole physical panel so every rule could be scored.

Across the 328 binary outcomes, the logistic control had the lowest Brier score at **0.12473**. It also led in each of the three repair groups. Fixed training scored 0.14858, self-play 0.15091, supervision 0.18324 and the base model 0.27562. A schedule can find one failure quickly while still predicting the other seven loads poorly. The result is specific to these selected repair families. The separate 196-drawing comparison remains the primary test.

## Try your own test order

Use [the portable AtomBench example](../examples/benchmark/first_miss.py) from a source checkout with Python 3.11 or later. The released 1.0 wheel and ZIP application also supply its Python helpers. Neither prompts nor practice examples include the outcomes of the new cases.

```sh
export PYTHONPATH=src
exercise=examples/benchmark/first_miss.py
python "$exercise" show 0
python "$exercise" export my-load-questions
python "$exercise" baseline > margin.jsonl
python "$exercise" validate margin.jsonl
```

Give the competitor only `questions.jsonl` and optionally `practice.jsonl`. Respond once to each of the 196 identifiers. The order below tries direction `26+` first and `37+` second.

```json
{"id":"miss-000","order":[4,6,0,1,2,3,5,7]}
```

Use all eight indices once per line. Duplicate, missing or extra answers invalidate the submission. The validator checks format without opening the force data. Keep the printed SHA-256 digest with the submission. The example baseline uses only the spring margins.

The checkout now includes the observations. Run the following after saving a submission. The source, released wheel and 1.0 AtomBench archive gave identical scores for all 35 built-in schedules on the Spark.

```sh
python "$exercise" verify
python "$exercise" score margin.jsonl
python "$exercise" replay league
```
 Check `study.all.tests` for the total number of attempts and `study.all.against_margin.saved` for the primary comparison. `saved` directly under `all` means the difference from always using all eight tests. The `valid_only` results require a valid failure to stop.

## Pick the first test on a wheel

[Save First Miss](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/first-miss.html) as an HTML file, or open [the local copy](../examples/benchmark/first-miss.html). It works offline. The page includes all 196 drawings and the 35 published schedules. There are no outcomes in this edition. To evaluate a new model without hints, use the exported questions above. This exercise shows competitors’ choices and an extra view of the atoms.

1. Start on **miss-001**, a wheel with cuts 02, 03, 04 and 07. The spring rule puts 2–6 + first. Its estimate of 42.902 millidegrees is 2.902 above the upper limit.
2. Select **3–7 +**. The two gold arcs now mark different sectors. The GPT-OSS self-play ensemble gives this sign a 5.17% chance of passing, just below the 5.22% it gives 2–6 +. Move 3–7 + to first, then try the arrow buttons to choose the rest of the order.
3. Choose **Next disagreement** to visit miss-051 and miss-195. These three cases are the only disagreements on the first test. Use **Start from** to compare the full order with another player. Each starting rule keeps its own edits while the file is open.
4. Select **Save all 196 orders**. Unchanged wheels keep their chosen policy. Load a saved file with **Load JSONL**. Each import creates a new starting rule. To reproduce the filename below, select **Spring margin** again before saving.

The gold atoms are the carbon sites that receive tangential force. In the original follower frame, sectors span 45° counterclockwise from the positive x-axis, starting with sector 0. The two sectors share the axial torque equally. The drawing uses the [same site assignments as the experiment](../src/atompile/free_states.py) before rounding for display. The picture shows the unloaded coordinates, with atom centers rounded to 0.01 Å. It omits the driver included in the mass.

```sh
export PYTHONPATH=.:src
python examples/benchmark/first_miss.py validate first-miss-margin.jsonl
python scripts/workshop/miss_desk.py
python scripts/check_miss_desk.py
```

The [builder](../scripts/workshop/miss_desk.py) verifies the frozen orders, the carbon cuts, the local atom arrays, the applied fields and the [page receipt](../reports/miss-desk.json). The [browser test](../scripts/check_miss_desk.py) requires Playwright and Chromium. It compares every preset with the portable scorer. On the blind page it exercises a separate synthetic set of outcomes in memory, including a miss at the eighth attempt.

## Check a test order against the actual runs

Open the [measured exercise](../examples/benchmark/first-miss-measured.html) or [download the file](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/first-miss-measured.html). The drawings, prompts and 35 initial orders match the blind version. This copy also includes the outcomes. Keep it separate from the inputs for any player you want to evaluate.

1. Choose **miss-195** with the spring margin. Press **Replay tests**. The first direction, 2–6 +, twists too far. Self-play spends one extra test here.
2. Try **miss-112**. The first test passes for both schedules. Self-play now gets to the same decisive sign on its second test, ahead of the spring rule. Compare costs across all 196 wheels.
3. On **miss-139**, turn on **Keep testing after an invalid result**. The unloaded reference did not converge. After all eight tests the correct status is **Open**. The switch changes how the measurements count and never changes the measurements.

To verify the [recorded page](../reports/miss-desk-measured.json) and exercise both stopping rules, run the following from a source checkout.

```sh
export PYTHONPATH=.:src
page=examples/benchmark/first-miss-measured.html
python scripts/workshop/miss_desk.py --grade 51348ad212aeaec2be88577250c8725d4df6db7ae7c23e654d62bba2f1780b7f \
    --page "$page" --receipt reports/miss-desk-measured.json
python scripts/check_miss_desk.py --page "$page" --sha256 61b066e3cae89bbf5699d22e8247a32db65df33f8d590dd6656a8f59edbd83e0
```
