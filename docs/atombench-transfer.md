# AtomBench transfer tests

[Public practice](atombench.md) measures seven skills on familiar machines. These tests ask whether a player can use one proposed edit on **new drawings**. Each study has its own target and measurement budget. Keep the results separate.

| Test | New starting drawings | Legal edits per drawing | Main comparison |
| --- | ---: | ---: | --- |
| [Interiors](bounded-chains.md) | 96 across three families | 20 | Weakest stiffness gain with a bounded reward |
| [Launch](launch-repair.md) | 128 tooth patterns | 48 | Additional passing starts with fallback |

The models, controls, scoring rules and exclusions were specified in the two study protocols. The portable benchmark recovers their decisions. It also offers a common text interface for new entrants. The recorded GPT-OSS players used task-specific logit comparisons and constrained decoding. They did not answer the text interface as chat models. A new run after publication is a replay on public problems. Original transfer results apply to the recorded participants on the specified physics models.

## Interiors

One drawing, one move. Remove a connected group of carbon atoms and fill another exposed edge, keeping both the composition and tooth geometry fixed. You get a menu of 20 legal swaps, numbered 0–19. Both endpoint descriptions give their angular and radial locations, height and predicted effect on whole-rim stiffness. Read the rounded strength field as `min(999, round(32 × log₂(1 + ppm)))`. Estimates use the original displacement field. They cannot tell you which of the eight sectors will limit the revised wheel.

The three families contribute 32 starting wheels apiece. Openings spiral along the radius, shift through the thickness in a vault, or fork near the outer edge. The test excludes earlier masses and both orientations of previously offered training swaps. It includes the first 32 eligible drawings under each family’s fixed rule. Do not renumber after a failed starting solve. The first missing identifier is `vault.005`.

For each chosen edit, compute the smallest of eight local stiffness changes `g` in parts per million. The main score averages `g / (2,000 + |g|)` over **all 96** drawings. A pass requires `g ≥ 2,000`. An unresolved edit receives −1. A missing, duplicated or invalid answer also receives −1. Record unavailable solutions and unresolved physical results separately. Reuse the same move on a second grid rotated 22.5°. The rotated grid checks sensitivity to load location. Do not give the model another choice.

The recorded designers score individual endpoint codes and add the scores for each allowed pair. The original comparison uses separate contexts and averages the three bounded self-play seeds **within a drawing** before comparing with the prior. The text version presents the same rounded features as explicit move rows. It withholds the unrounded estimate and site IDs. The Estimate engineering control has access to the unrounded initial estimates. The study also checks a second way to evaluate the model context.

The [prompt generator](../src/atombench/interiors.py) builds exactly 96 UTF-8 JSON Lines rows from the [locked menus](../reports/new-wheels.json). Sorted JSON keys, no extra spaces and one newline per row give 131,782 bytes and SHA-256 `a2c2530b8720a7cea06ae2883f94d3de162373507830ae801c320cce257c7d1e`. All 2,611 endpoint descriptions were compared with the frozen player inputs before grading.

### Try one wheel offline

Run from the [installed commands or single file](atombench.md#start-offline). Save each set of answers in a new directory.

```sh
atombench interiors list
atombench interiors show spiral.000
atombench interiors export new-wheels
atombench interiors replay prior --save baseline
atombench interiors score baseline/answers.jsonl --strict
atombench interiors replay bounded-league-2731503
atombench interiors board --shared
atombench interiors verify
```

The questions in `new-wheels/questions.jsonl` contain only IDs and prompts. For a submission, write one JSON object per line, such as `{"id":"spiral.000","move":3}`. Use the exact ID and one integer from 0 to 19. Submit a single file. The scorer checks that same choice on both grids. Use `--json` for per-family scores. Only after the run, inspect a full menu of outcomes with `atombench interiors explain spiral.000`.

To run a model, use [the same settings and transport rules](atombench.md#run-your-model). Send `{"move":3}` as a reply with the ID omitted. Use `atombench interiors run my-attempt --settings settings.json` then `atombench interiors inspect my-attempt`. In Python, pass `track="interiors"` to both `runner.collect` and `runner.inspect`. The grader counts invalid replies even if a player fails to finish a drawing. An interrupted stream leaves a partial run.

The [recorded experiment](bounded-chains.md#did-limited-corrections-beat-the-physical-prior) found **44 of 96** passes for the prior. The limited self-play model across three seeds passed 131 of 288, compared with 111 of 288 for unrestricted self-play. On the main reward it trailed the fixed prior by 0.00239. The portable runner checks 5,952 saved choices across both context paths, including fixed rules. The `best` row sees the original grid’s answers and must reuse its chosen move on the rotated grid. The research report also computes a separate hindsight ceiling for each grid.

## Launch

Start with a sixteen-tooth follower and its 128 estimated outcomes. Change one tooth to one of the other three cuts. Moves are numbered 0–47 by increasing tooth index and then increasing new digit, skipping the current digit. A model may inspect the original result only. It gets one trial. Keep the edit only if the total number of passing starts increases. The score is the mean increase over **all 128** new drafts. Missing, duplicated and invalid answers receive zero gain. Report changes before fallback as well. A useful edit can still lose an opening the old gear had passed.

The [portable reader](../src/atombench/launch.py) numbers the new test drafts `launch.000` through `launch.127` in the original panel order. Each bit in the starting mask corresponds to one condition and one opening, with bit number `8 × opening + condition`. Each line of the prompt lists the openings for one condition. When reporting reliability, count both gains and losses on accepted edits. For example, gaining three passing starts while losing two counts as one net gain.

Keep the 16 repeated examples out of this comparison. Check [which words and rotations were excluded](launch-repair.md#which-drawings-can-the-model-see). The original player sees a bit grid for the draft. The condition choices of the opposing policy inform training. They do not alter which launches the evaluator checks. These scores use 20 fs interpolated estimates. Finer grids and direct contact checks are separate evidence.

The input file contains 107,136 bytes of UTF-8 JSON Lines with sorted keys, no extra spaces and a final newline. Its SHA-256 is `9e971311db6f73af353668d46aad9e20264c197402efef89528109020ca292f9`. We froze those bytes from the [original observations](../reports/launch-training.json) before recording the players’ choices and running any test edits. The drafts initially pass 13,472 of 16,384 starts.

### Try one repair offline

Use a new directory for every export or set of answer files.

```sh
atombench launch list
atombench launch show launch.000
atombench launch export fresh-starts
atombench launch replay table --save table-moves
atombench launch score table-moves/answers.jsonl --strict
atombench launch replay ensemble
atombench launch board
atombench launch verify
```

Give the player only the prompt from each row of `fresh-starts/questions.jsonl`. For example, return `{"move":31}` for action 31. A saved answer must also carry the ID, as in `{"id":"launch.000","move":31}`. Use the same [transport settings](atombench.md#run-your-model) with `atombench launch run`. After committing your answers, try `atombench launch explain launch.000` to inspect the original drawing, all 48 alternatives and their changes by starting condition.

Count the number of starts that pass after the change, subtract the count for the original drawing and keep the larger of this difference and zero. Average over **128 drawings**, including invalid, repeated and missing decisions as zero gain. The report also gives the signed change before fallback. A winning proposal can still cause a new failure. `accepted_losses` counts previously successful starts that stopped working even among the accepted repairs. The player called `best` sees all the outcomes in advance.

On the [original 20 fs test](launch-repair.md#did-self-play-beat-the-table), the training table gained 3.320 starts per drawing. Self-play averaged 2.479 across three training seeds. Its ensemble, which chooses a single move after combining model scores, gained 2.508. The original base model gained 1.391. Use the table as a reference when reporting a new model’s result. The benchmark scores these estimates even when a finer test changes the outcome.

### Learn a repair rule from one training file

How did the table beat the trained players? The [standalone example](../examples/benchmark/learn_launch.py) learns a lookup table. Each entry describes a tooth position, the existing cut and its replacement. Out of four cuts, each has three legal alternatives. That gives **192 entries** across 16 teeth.

Install [the 1.0.0 wheel and Hub reader](release-1.0.md#install-the-command-lines). Run from a checkout or put the [example file](https://github.com/NTitterton/atompile/blob/v1.0.0/examples/benchmark/learn_launch.py) at the path below. The commands create `launch-input` and `my-repairs`. Both names must be unused.

```sh
atompile download start-repairs --table trials train --limit-mb 3
atombench launch export launch-input
python examples/benchmark/learn_launch.py \
  artifacts/tables/start-repairs/data/trials/train/trials-train.parquet \
  launch-input/questions.jsonl my-repairs
atombench launch score my-repairs/answers.jsonl --strict
atombench launch replay ensemble
```

The learner reads only the 1,686,119-byte training file and the 107,136-byte question packet. To run it in isolation, move the script and these two inputs to a separate directory and adjust the paths. It needs only Python and PyArrow. The script checks both input hashes. The exported question IDs connect answers to the grader. **Only the 16 current cuts influence the choice.** The rule ignores the draft’s launch feedback.

For each of the 512 training drawings, count the passing starts of the original and all 48 edits. An edit that ties or loses earns zero because we keep the original. For each edit type, divide the total gains by the number of times it was available, including failures. Pick the largest mean on a new drawing. Break ties by move number.

Open `my-repairs/table.csv` and find tooth 5 with current cut 2. The replacement cuts 0, 1 and 3 gained 270, 340 and 260 starts respectively over 116 training cases each. On `launch.000`, the best of all 48 scores is **340 / 116 ≈ 2.93**. Move 16 replaces cut 2 with 1. That training mean estimates the gain. The [direct check](launch-repair.md#which-repairs-held-up-under-direct-forces) gained one start when each start had to pass at both step sizes. It fixed five failures and lost four previous successes. At each step size separately the edit tied the original.

The example should reproduce all 128 choices of `atombench launch replay table`. It improves 88 drafts, ties 15 and worsens 25 before fallback. Accepting only improvements gives **425 more starts**, or 3.3203 per draft. The trained ensemble gains 321 on the same 20 fs estimates. For a different policy, keep the same input files and change the selection function before scoring. The answers are public, so further tuning on this set is exploratory.

### Try 512 new Launch questions

The [Neighbor Repairs supplement](neighbor-repairs.md#play-the-512-follow-up-questions) exports another 512 prompts and grades one submission on the same 48 legal edits. It includes a fresh panel, a single-file answer format and recorded choices for both matching and shifted reports. Run the example from the current repository checkout. Keep the score separate from the original 128.

## Preserve

One improved launch cannot compensate for a broken one on this task. The [2,048 Preserve questions](protected-starts.md#try-the-preserve-questions) use fresh drawings and the Launch action numbering. Every answer gets one edit and one point at most. An unchanged total gets zero. This is a separate follow-up and leaves the 1.0.0 scores intact.

To [grade a submission](protected-starts.md#try-the-preserve-questions), run `PYTHONPATH=src python examples/benchmark/preserve_play.py score answers.jsonl` from a current checkout. Use `verify` to reproduce 50 reference scores and the maximum of 1,078 wins. The [historical screen](protected-starts.md#did-self-play-protect-more-starts) measured all 48 replacements per gear at 20 fs. This score refers to that screen even if a finer test changes an individual grade.

## Inspect a proposed change

[One Inspection](one-inspection.md#try-one-inspection) gives you 128 original starts on each of 2,048 new drawings. As a tester you get one check per proposed edit. Catch a start that used to work and now fails. As a designer you get one edit. Make another start work while keeping every previous success. The same set of drafts supports both roles.

## Evidence and reuse

Both studies freeze decisions before reading the measurements used for grading. In Interiors, the independent force calculations can run while the designers train. In Launch, only draft measurements are available on the withheld split before the choices are published. Use [the exact experimental rules for Interiors](../configs/bounded-chains-3.json) and [Launch](../configs/launch-repair.json) when reconstructing the original comparisons.

The starting drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Retain the [original notice](../third_party/Diamond_Machine_Parts.LICENSE). New prompts, decisions and measurements © 2026 Nick Titterton, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Predict the eight signed loads

[Eight Signs](eight-signs.md#try-eight-signs) asks for probabilities on 196 fresh wheel drawings. The inspector tries to choose the signed test on which the forecaster makes the largest error. Each role gets 88 historical examples and the same eight spring estimates per question. Export the practice files with `PYTHONPATH=src python examples/benchmark/predict_signs.py export forecaster forecast-input` or substitute `inspector` and a new folder.
