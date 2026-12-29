# Can a gear that bends too far be repaired at the same mass?

[Two lightweight pairs](lighter-gears.md#how-light-was-the-best-passing-pair) passed the recovery checks but missed the deflection limit at all four signed loads. Both weigh less than the lightest confirmed pass. **Regrow** lets a designer move material through the body of one of these gears 36 times. Can either shape meet its original requirements without getting any heavier?

| Starting gear | Pair, Da | Deflection range, mdeg | Mass below lightest pass, Da |
| --- | ---: | ---: | ---: |
| 240317-refresh-434 | 113,514.414 | 41.650–41.687 | 1,639.714 |
| 240318-once-411 | 113,986.875 | 45.291–45.410 | 1,167.253 |

The [load and release exercise](compliance.md#the-design-brief) requires 20–40 millidegrees at ±1,000 pN nm, small residual motion, intact bonds and a resolved numerical solution. Use the **original** ±0.5° search limit. Keep the starting shapes, support and load definitions fixed. An unresolved result does not earn a pass.

## What can evolve?

The starting points have different histories. The first had its energy map updated as material was removed. The second came from a fixed map. Either can now fill a hole, thicken a thin connection or branch in a different direction by [moving a short chain of carbons](material-swaps.md#which-moves-go-first). The edits preserve the exact carbon, hydrogen and carbon bond counts, balance tolerance, shaft, rim, working teeth and driver. Chemistry and geometry checks remain in force.

1. Generate a [Sectors menu](sectors.md#what-can-the-model-change) for the current shape. Use the same deterministic mixture of three highly ranked and three sampled options with shuffled letters. Exclude training drawings, exact training exchanges in either direction and drawings already evaluated on this path, including its start.
2. Ask the designer which letter to try. A model sees the whole-rim estimate and the six numerical descriptions. It gets no previous answers and cannot request a force calculation. The shape it keeps determines which edits become possible next.
3. Measure the selected edit with the [whole-rim spring model](body-response.md#what-the-score-means). Keep a strict increase in stiffness. Otherwise retain the parent and omit the attempted drawing from subsequent menus. A failed solve consumes an attempt. Stop at 36 attempts or when a complete menu cannot be built.
4. Commit every final shape and the full search history. Measure the [two physical load cycles](lighter-gears.md#which-shape-wins) on each distinct finalist twice on the same Spark, using AIREBO. Check all saved states and report all outcomes. Never use the force-field results to choose between attempts.

## Which methods get the same budget?

Use frozen [GPT-OSS-120B Sectors players](sectors.md#what-did-the-players-learn-on-the-ellipse-drawings). Compare the base model, supervision, reward training with a uniform tester, and self-play. All three fitted seeds enter each learned method. The Sectors tester has no control over the two prescribed load cycles. It originally learned to challenge individual sectors. Repeated edits followed by a twist of the **whole** rim are a transfer test.

Include the first shuffled letter, the largest estimated gain, the largest estimated gain minus loss and the original ridge regression. One more search evaluates all six letters on a common parent and keeps the best strict improvement. This last method gets six menus instead of 36. Each method has the same 36 new candidate solves and one submitted design per starting gear. Menu construction also uses a spring solve on the parent. Count that cost separately. Identical prompts or drawings may share calculations but still count against each player's allowance.

The [primary comparison](../configs/regrow.json) is the self-play pass fraction minus the supervised pass fraction. Give each of the two parents and each training seed equal weight. The two failures were chosen deliberately. The six choices per trained method cannot support a population estimate across gear families.

## What was already known?

We designed this test after the original load measurements, the [material exchange study](material-swaps.md#did-the-spring-winner-pass-the-atomistic-test), the Sectors training results and a count of [carbon routes](bond-routes.md). We had checked the menu sizes on six lightweight designs. The two chosen bodies had 456 and 432 candidate exchanges before filtering. Their best displayed initial net estimates were very different, 26,727 and 36 parts per million respectively. No new candidate stiffnesses were needed to make that check. We fixed this plan before grading the original Sectors evaluation.

## How much can the first move change?

The [starting record](../reports/regrow-start.json) fixes every carbon index, all six legal exchanges on each gear and the original numerical coefficients. The generator excluded 6,971 training drawings and 4,588 training exchanges in either direction. The listed numbers are **estimates** in parts per million. None use a child solve.

| Parent | Whole-rim spring score, Å² | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 434 | 264.5900778 | 26,727 | 24,926 | 10,758 | −630 | 16,494 | 898 |
| 411 | 248.2578023 | 36 | −214 | −1,091 | 0 | 25 | 11 |

Both designs bent too far. The discrepancy between their menus matters because improving the current shape can expose new chains. A low initial estimate need not preclude a larger improvement after more exchanges.

The opening assumes the [original sources and exclusions](../src/nanollm/workshop/regrow.py). Recreate it with the following command.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/workshop/regrow_start.py --verify
```

The [referee](../src/atompile/regrow.py) checks that the original drawing never returns, a rejected drawing cannot be tried twice, all six choices in a batch count against its allowance and the tester cannot override the designer. Each outcome keeps the whole menu, selected letters, measured stiffnesses or numerical errors and the letter retained, if any.

## How can anyone replay a search?

The [scheduler](../src/nanollm/workshop/regrow_sim.py) collects the current choices of every active player before measuring the new candidates. A drawing that fails a numerical spring check costs one trial. An infrastructure error stops the process. Questions, menu calculations and measured candidates each have a separate counter.

| Calculation | What must match to reuse it? | What is charged? |
| --- | --- | --- |
| Parent spring solve and offered edits | Same drawing and same set of tried drawings | One per menu, including the last if it has fewer than six options |
| GPT-OSS prefix and all restricted scores | Exactly the same question text | One prompt per model decision, including repeated prompts and their tokens |
| Candidate spring solve | Same edited carbon sites | One per submitted letter, six at a time for batch search |

The [prediction code](../src/nanollm/workshop/regrow_players.py) runs GPT-OSS-120B with the original tokenizer and the original Sectors adapters. At every new prompt it computes the base and all twelve adapter outputs independently at batch size one. Only the designated designer's choice controls that path. The log includes the other outputs for verification. Packing questions from different turns into the same operation for replay does not let those questions attend to each other.

The [CPU reader](../src/atompile/regrow_paths.py) needs the checkout's reports, with no checkpoint or hidden states. It checks the selected letters, exclusions, carbon site updates, retained edits and budgets. Rerunning the spring solver additionally checks whether the menus and numerical scores themselves are correct. A separate GPU pass tests the recorded activations and all logits on the concatenated list of distinct questions.

### Run the players

Use a separate [Spark training environment](../AGENTS.md#checks), the pinned GPT-OSS-120B checkpoint and the original exported Sectors package with manifest `45312ba2e0afb58a03e8ab9f45c0047a570bba70dd5fa7b1160cae2debaaa93a`. Provide its folder to `--players` and the checkpoint root to `--checkpoints`. Use a fresh path for each report. The cache can resume an interrupted run with identical inputs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -- --players "$PLAYERS" --checkpoints "$CHECKPOINTS" \
  --paths runs/regrow-paths.json.gz --report runs/regrow-choices.json
mkdir -p runs
python scripts/workshop/regrow_players.py play "$@" \
  --seal 2dd9d4ce00d908315213bfa68920a52892784b17d1ae52c5872e1a7cefc34b56
SEAL=$(shasum -a 256 runs/regrow-choices.json | cut -d' ' -f1)
python scripts/workshop/regrow_players.py verify "$@" --seal "$SEAL"
python scripts/workshop/regrow_players.py replay "$@" --seal "$SEAL" --proof runs/regrow-replay.json
```

## How does the final test work?

The [load experiment](../scripts/workshop/regrow_response.py) requires a matching decision ledger and full model replay. Each distinct submitted gear has one directory of positions and internal forces. The two signed cycles start at zero and continue from the immediately preceding state, including during unloading. There is no opportunity to switch gears after the first cycle.

The [check](../scripts/workshop/check_regrow.py) reconstructs the rim angle, both torques, potential changes and return displacements in the finished drawing’s site order. It calls the force engine again and estimates holding torque from energy differences at angular increments of 0.00001 and 0.000005 radians. A numerical failure keeps its partial record. If an unchanged gear is submitted, its readings must reproduce the original nine.

The [scorer](../src/atompile/regrow_results.py) assigns a shared finalist's result to every player that submitted it. For learned methods, count three seeds on each of the two starting drawings. Keep an unresolved test in the denominator with no credit. Report all outcomes on the distinct drawings too. The mass ranking includes only passes.

For fresh results provide the SHA-256 of the choices and replay reports as `CHOICES` and `REPLAY`. Point `LIBRARY` at the same [serial LAMMPS build](bevel-flex.md#reproduce-the-comparison). The script takes its drawing list from the public decisions. For an existing result with saved states, use `--verify` alone. When creating a new grade, first run the last command with `--record`. The final grading command works without the states or the force engine.

```sh
report_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
set -- --choices "$CHOICES" --replay "$REPLAY"
for op in --record --verify
do
    python scripts/workshop/regrow_response.py "$@" --library "$LIBRARY" "$op"
done
set -- "$@" --loads "$(report_digest reports/regrow.json)"
for op in --record --verify
do
    python scripts/workshop/check_regrow.py "$@" --library "$LIBRARY" "$op"
done
python scripts/workshop/regrow_report.py "$@" --verify \
  --audit "$(report_digest reports/regrow-audit.json)"
```

## How far could the search move the material?

All thirty paths used their 36 trials. They accepted **285 of 1,080 attempted edits**. Each acceptance restored a chain and removed a chain of equal length elsewhere. The accepted steps restored 1,718 carbon sites in total, counting a site each time it was filled. A total of 25 different drawings remained. The [complete ledger](../reports/regrow-choices.json) and [ordered histories](../reports/regrow-paths.json.gz) include the failed attempts and all ten model players on both starting shapes.

The table gives the percentage increase in the **whole-rim spring estimate** relative to each starting point. For a learned method we show the mean across its three frozen seeds. The other methods have one entry for each gear.

| Method | Gear 434 | Gear 411 |
| --- | ---: | ---: |
| GPT-OSS base | 3.790% | 0.453% |
| Supervision | 3.930% | 0.732% |
| Uniform tester | 3.694% | 0.719% |
| Self-play | 3.434% | 0.602% |
| First letter | 3.593% | 0.530% |
| Estimated gain | 4.687% | 1.353% |
| Estimated gain minus loss | 4.687% | 0.961% |
| Ridge regression | 3.790% | 1.646% |
| Six trials at a time | 3.329% | 0.436% |

The top two estimates on gear 434 led to the same drawing. On gear 411, whose opening estimates were small, the ridge policy found the largest increase. On this proxy self-play trailed supervision on both gears. The test of recovery and actual deflection at the submitted mass remains separate.

### What was repeated?

The players were charged for 1,020 menus and 1,080 candidate solves. The simulator needed only 868 distinct menu calculations and 718 candidate solves. All 720 model decisions cost 245,092 prompt tokens before exact reuse. Inference required 542 unique questions and 184,582 tokens. Each question went through base GPT-OSS-120B and every Sectors adapter even when only one answer controlled the search. The CPU replay reproduced the menus, decisions and stiffness estimates from the starting gears. A [second GPU run](../reports/regrow-replay.json) on the same Spark used the 542 questions in a single list and reproduced all 49,864 restricted logits across 7,046 player and question pairs. The base and learned designers scored six actions each. Each tester scored eight sectors. Only the designated designer controlled an edit. The replay covered the other responses as well.

## How close did the repairs come?

**All 25 distinct finalists recovered. All 25 bent too far.** The four loaded points on every drawing exceeded the 40 millidegree limit. No calculation was unresolved. Each trained method tried six paths, three for each starting point. Neither self-play nor either training control earned a pass. The paired difference in pass rate was zero for all seeds.

Compare drawings using the largest of their four measured deflections. The nearest miss on both gears came from the supervised player with seed 2731504. This comparison after measurement describes the results. We did not select a model for the original evaluation from those outcomes.

| Parent | Distinct repairs | Initial maximum, mdeg | Best repaired maximum, mdeg | Amount over limit, mdeg |
| --- | ---: | ---: | ---: | ---: |
| 434 | 11 | 41.687 | 40.407 | 0.407 |
| 411 | 14 | 45.410 | 44.587 | 4.587 |

At the same 113,514.414 Da, the closest repair of 434 accepted eleven exchanges. The deflections were 40.3959, 40.4063, 40.3963 and 40.4067 millidegrees. The engineering rule with the highest spring estimate gave 40.4380 at its worst load. The margin between them is small next to the remaining gap. On gear 411 even the nearest miss would need to reduce its maximum by more than 10%.

All 100 unloaded returns were within 0.00132 millidegrees and the largest movement from the reference zero was below 0.000017 Å. The 225 [measurements](../reports/regrow.json) include one initial zero for each drawing. Independent runs on the same Spark matched their arrays. The [audit](../reports/regrow-audit.json) covers 2,060,568 atom records. The largest difference between holding moment and energy derivative was 0.071 pN nm or less. The [grades](../reports/regrow-results.json) retain all thirty paths, including those reaching identical final drawings. The [checks](../tests/test_regrow_measured.py) recover the pass counts from the individual judgments.

These results leave the [lightest measured passing pair](lighter-gears.md#how-light-was-the-best-passing-pair) unchanged in this experiment. Improving the spring estimate and recovering after unloading were insufficient. The loaded angle itself needs to enter a further search.
