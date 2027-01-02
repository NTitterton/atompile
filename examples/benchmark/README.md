# Try the machine questions

[**AtomBench**](../../docs/atombench.md) runs the same seven events from a wheel or a single Python file. You can [connect your own model](../../docs/atombench.md#run-your-model) and replay all 29 recorded players from any folder.

[**Try seven questions offline**](practice.html) · [Original questions](questions.jsonl) · [Reordered questions](rotated.jsonl) · [What counts in each event](../../docs/machine-practice.md)

Play the designer. Read each prompt independently. Choose one displayed letter A through F. The six letters are local to a question. You may change your answer between different questions. Keep each set of answers separate and make only one attempt per prompt, without tools, additional examples, or feedback between attempts.

The first file has 384 questions. A second file gives 288 of them with the same options in a different order. The forecast categories stay fixed and have no second copy. A letter can correspond to a different physical action in the second file.

Save one JSON object per line. The following lines demonstrate the format with arbitrary answers.

```jsonl
{"id":"output.000","answer":"A"}
{"id":"forecast.000","answer":"E","probability":0.3}
```

Only a forecast may include a probability. It gives the chance of **passing**, regardless of the letter selected. Without it, A implies a chance of one and every other choice implies zero. Missing and invalid submissions earn no credit. Make your choices on the original file before looking at the other order. Open the [score and review instructions](#review-after-an-attempt) after finishing.

The source drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Keep the [original notice](../../third_party/Diamond_Machine_Parts.LICENSE). The new practice questions are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Learn which tooth to change](../../docs/atombench-transfer.md#learn-a-repair-rule-from-one-training-file) from AtomPile and submit all 128 choices to the launch grader. The [learner](learn_launch.py) only needs PyArrow and two input files.

## One Inspection

[Export the two sets of questions](../../docs/one-inspection.md#try-one-inspection) with [inspect_launches.py](inspect_launches.py). Read a gear and 128 original launch results. You can propose a repair or predict where each proposed edit will break a good start. This extension has its own scores.

## Try it yourself

Open [practice.html](practice.html) in a browser from your checkout. You can also [download the single file](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/practice.html) and open it locally. It contains the two public question lists. It has no model predictions or answer key. The page does not send responses to any service.

1. Play one example from each event. Each is the first original question of that event. The form moves these seven to the front for human practice. Give models the original files in their published order.
2. Lock each choice once. For a forecast you may also enter the chance of passing as a percentage. An entry of 30 becomes `"probability":0.3` in the answer file.
3. To pause, use **Save progress**. Open the page again and choose **Resume from file**. Only locked choices carry over. Closing the page discards unsaved progress.
4. Use **Export original** for `my-original.jsonl`. You can stop after seven or continue to 384. The export keeps the original order. The remaining 377 count as missing if you stop at seven.
5. After the original set, try the same physical choices with different letters. Use **Export reordered** for `my-rotated.jsonl`. Keep these files separate, since the same ID can occur in both.

From the repository root, `python scripts/workshop/practice_form.py` checks the form against the two frozen question lists. Add `--write new.html` to build a fresh copy.

## Read an existing submission

The [28 GPT-OSS players](../../docs/machine-practice.md#did-gpt-oss-follow-the-same-option) and [Inkling](../../docs/machine-practice.md#did-inkling-follow-an-option-when-it-moved) answered every prompt. For a blind attempt, submit both orders before reading their predictions. You can [recover the letters and pass probabilities](../../docs/machine-practice.md#read-a-submitted-decision-before-grading) with standard Python. The [event scores](../../docs/machine-practice.md#what-did-the-models-get-right) include the physical checks and both model families.

## Review after an attempt

Save your progress before leaving the form. The separate [review tool](../../scripts/workshop/practice_review.py) uses that JSON file to compare your choices with any of the 29 published participants and the simple rule. It also works without an attempt. Each event shows its own primary score and all six outcomes for each problem. For a repair, the displayed starts belong to the machine kept after screening. Changing the proposed action can still leave the same draft installed.

Open [review.html](review.html) from the checkout or [save a copy](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/review.html) for offline use. This file contains the answers. Keep it closed during a blind attempt. Use the progress file from the practice form to include your own results.

For the command line, run these examples from the repository root with Python 3.11 or newer. The first scores your exported answers. The others check one Sectors self-play player, Inkling and the engineering rule using the [answer key](key.json).

```sh
cd examples/benchmark
python score.py my-original.jsonl --rotated my-rotated.jsonl
python score.py answers.jsonl --rotated reordered.jsonl
python score.py inkling.jsonl --rotated inkling-rotated.jsonl
python score.py --control rule
```

The included GPT-OSS example uses `sectors.2731503-league`. The [full comparison](../../reports/practice-scores.json) includes each seed separately.

## Follow a choice across six orders

Open [six-orders.html](six-orders.html) or [download a standalone copy](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/six-orders.html). It displays the correct answers. Try the questions first.

Choose an event and a GPT-OSS player. Each row is the same physical option under six different letters. A diamond marks the model’s choice for that call. Select any call number and expand the prompt to see the exact inputs. The last column combines all six calls. To reproduce that player’s answers, [download the scores and pool them](../../docs/six-orders.md#test-a-model-with-all-six-orders).

## Guess a torque direction

Open [guess-torque.html](guess-torque.html) in your checkout or [save a copy](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/guess-torque.html). The gear is already moving when the push begins. Does the torque turn it clockwise or counterclockwise? Choose once to see what the same gear would have done with no push or the opposite one.

The exercise selects one sign at random from each of [24 heated starts](../../docs/warm-rim.md). At the end, review any answer and compare your result with [two observers](../../docs/torque-reading.md) on exactly the same readings. The order and signs change on reload. This practice exercise includes the answers and has no effect on the seven scored events above.

## Eight Signs

Run [`predict_signs.py`](predict_signs.py) with the [checkout instructions](../../docs/eight-signs.md#try-eight-signs) to try a probability forecast or challenge a model on a signed load. Keep the four presentations of each wheel together. Each wheel contributes one observation to the final score.

## First Miss

[Try the offline exercise](first-miss.html) or [save the file](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/first-miss.html). On miss-001 try moving 3–7 + ahead of 2–6 +. [The walkthrough](../../docs/first-miss.md#pick-the-first-test-on-a-wheel) explains how to edit and export a complete submission. This version contains no measured grades.

[Replay the recorded tests](first-miss-measured.html) or [save the measured edition](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/first-miss-measured.html). Try [wheels 195, 112 and 139](../../docs/first-miss.md#check-a-test-order-against-the-actual-runs) to see where self-play costs an extra test, saves one, or cannot decide whether the gear works.

Pick which signed load to test first on each gear. [Export 196 prompts and 88 historical examples](../../docs/first-miss.md#try-your-own-test-order) or [validate a schedule](first_miss.py) with the 1.0 AtomBench tools. Keep the orders separate from the nine-task comparison.

## Cut Walk

[Open the exercise](cut-walk.html) or [save an offline copy](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/cut-walk.html). Starting from `02·05·10·19`, try to get six of the eight twists into the target range in three swaps. See [a worked route](../../docs/cut-walk.md#play-on-one-wheel). Practice uses spring estimates only.

[Play with recorded tests](cut-walk-measured.html) or [download the measured edition](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/cut-walk-measured.html). Use the same swaps to compare the estimated and measured pass counts. The [walkthrough](../../docs/cut-walk.md#replay-the-same-route-with-measured-tests) explains why the first swap already gets six passes. Keep this answer key away from evaluated players.

[Take three turns](../../docs/cut-walk.md#give-another-model-a-turn) with the [host script](cut_walk.py). Exchange one carbon path at a time while keeping the same mass. Each observation includes the results so far and the legal next drawings. Test the interface with synthetic pass bits or export the 196-drawing catalog without answers.

## Compare two players offline

Save [models.html](models.html) and open it in a browser. The page contains results from all nine tasks, including the 2,048 Inspect Design and 2,048 Preserve drawings. It needs no server or model weights. It reveals test answers, so finish a blind attempt first.

Select any two players, then choose **Only A**, **Only B**, **Both** or **Neither**. Use the arrows to move between drawings. Pick a start to compare how each edit affected it. You can export the 2,048 decisions for an event or the scores for all nine. The [study](../../docs/direct-events.md#what-did-the-public-questions-measure) explains how to read the scores and their units.

To verify the [recorded build](../../reports/model-board.json), run this from the repository root in the CPU environment. It checks all submissions and rebuilds the page in memory.

```sh
PYTHONPATH=.:src python scripts/workshop/model_board.py --report fd7353e74ace3efc559c9b82033997decd2748744bbad0752401fcae6bb0d08c
```

## Run the nine additional tasks

Start with four bids. Use the [event runner](events.py) in the current checkout alongside the AtomBench 1.0 library. It calls a user-supplied adapter once per prompt. The host keeps the ordering, checks the files and applies the original graders. No hosted service or account is required.

```sh
export PYTHONPATH=src
task=examples/benchmark/events.py
python "$task" list
python "$task" verify
python "$task" show torque-bid 0
python "$task" export torque-bid runs/torque-packet
```

| Event | Prompts | Unit of comparison | Return field |
| --- | ---: | --- | --- |
| [torque-bid](../../docs/torque-bids.md#try-it-with-atombench) | 4 | One bid per gear, credit in pN nm | `torque_pN_nm` |
| [torque-forecast](../../docs/torque-bids.md) | 28 | The same four gears across seven levels | `probabilities` |
| [support-repair](../../docs/paired-supports.md#bring-another-model) | 640 | 80 matched pairs, worst margin in millidegrees | `choice` |
| [support-load](../../docs/paired-supports.md) | 640 | Four directions per menu, one per candidate repair | `axes` |
| [sign-forecast](../../docs/eight-signs.md#try-eight-signs) | 784 | 196 wheels with eight signed loads each | `probabilities` |
| [sign-inspect](../../docs/eight-signs.md) | 784 | Find a likely error of the self-play forecaster | `weights` |
| [preserve](../../docs/protected-starts.md) | 2,048 | Fix a failed start and break none | `move` |
| [inspect-design](../../docs/one-inspection.md#try-one-inspection) | 2,048 | The repairer sees three original launch grades | `move` |
| [inspect-test](../../docs/one-inspection.md) | 2,048 | Inspect one old pass for each of 48 proposed edits | `checks` |

The [prompt-only tables](../../docs/atombench-data.md#nine-more-tasks) preserve the exact files and grouping. The [question list](../../reports/extension-questions.json) pins **9,024 calls** by count and SHA-256. It includes all four menu rotations for the support and signed tasks. Multiple calls can concern the same machine. The freely chosen bid and the bid derived from probabilities are separate events. The practice suite above, [Cut Walk](#cut-walk) and [Two Bridges](../../docs/two-bridges.md#choose-between-equal-mass-wheels) have different action spaces. Their scores stay separate.

For a constrained model comparison, see [the nine tasks with GPT-OSS and Inkling](../../docs/direct-events.md). It uses the released text unchanged and supplies the legal answer markers after the question.

### Collect a run

In Python, try a rule that always abstains. This takes four calls and leaves a complete result for the torque grader. Use fresh directories.

```python
from examples.benchmark import events

def abstain(item):
    return {"torque_pN_nm": 0}

events.collect("torque-bid", "runs/zero", abstain, events.EXAMPLE)
print(events.inspect("runs/zero")["attempts"])
```

For a model, replace the rule with a function that accepts a dictionary with `id`, `prompt` and `reply`. The last field describes the JSON value to return. For example, the first torque question expects a response like `{"torque_pN_nm": 1000}`. The runner supplies the ID. If a response includes one, it must match exactly. Use a fresh conversation for every request and report any formatting instructions in the settings. Give the model the prompt and reply requirements only. Never give it the repository, grade, other answers or simulator access.

To run the same protocol from another language, start a child process. Read one JSON line from its standard output and send exactly one newline-terminated reply to its standard input. Keep each reply within 4,096 bytes including the newline. The receipt goes to standard error at completion. For the settings file supply a model name and revision, adapter, hardware, decoding and prompt format. Use batch size one and null for an unknown cost. Keep credentials out of settings and outputs.

```sh
mkdir -p runs
python "$task" settings > runs/settings.json
# Edit the settings to describe your model before launching this command from a driver.
python "$task" run torque-bid runs/bids --settings runs/settings.json
```

### Check before grading

Use [the comparison script](../../docs/direct-events.md#compare-your-model-on-the-same-drafts) to compare a completed run with GPT-OSS, its task adapters or Inkling. Launch design comparisons also show which side won the disputed drafts.

```sh
python "$task" inspect runs/zero
python "$task" score runs/zero
```

The first command verifies the run and reports latency including adapter overhead. It does not read test answers. The second uses the event’s own grader once `list` shows `grade_available`. A run collected before the results are public will still work after the answer keys arrive if the question hashes match.

* Keep `answers.jsonl`, `timing.jsonl` and `run.json` together. The local hashes can expose changed files. They cannot prove when a prediction was made. To make a prospective claim, publish the run digest before seeing evaluation results.
* A missing or malformed response receives the task’s penalty. For an inspection, the grader can still count other valid checks on that line. The final score includes illegal choices and the effects of incomplete rotations. An interrupted connection produces no receipt. No failed round gets a free retry.
* Costs and model settings are supplied by the operator. The host has no provider client and does not send a prompt anywhere by itself. A public score is a reproducibility result on exposed problems.

## One more start

Try an agent in the [128-call repair game](../../docs/repair-budget.md). You need Python 3.11–3.13 and two files, [one_sweep.py](one_sweep.py) and [sweeps.js](../../site/sweeps.js). Run from the checkout, or put `--data /path/to/sweeps.js` before the command. The program reads the pinned data as JSON. It never executes the script. These 2,048 drafts and their outcomes are public. This exercise gives an agent feedback from saved 20 fs contact fields. Use fresh drawings for a blind comparison.

```sh
game=examples/benchmark/one_sweep.py
python "$game" show 421
python "$game" replay 421 league --stop 47
python "$game" replay 421 league --save league-421.json
python "$game" check league-421.json
python "$game" verify
```

On draft 421, call 47 recovers start 125. Stop there and the original gear stays in place. The last remaining pass needs call 128. Only then does the score climb from 0 to 1. The [browser](../../site/README.md#one-more-start) exports the same format. A partial log is valid evidence of progress. `done` is null until the run finishes. The checker replays payments and answers, the named team’s order if applicable and the final decision. `verify` reconstructs all 11 teams’ packed records and compares their hashes.

### Give a player one answer at a time

Run `python examples/benchmark/one_sweep.py play 421 --save my-421.json`. Read the first line of JSON. The 128 original grades are free. `working` lists the passes. `reserve` is the subset with [more margin](../../docs/one-inspection.md#which-starts-were-vulnerable). `starts` gives the opening, motor and initial state for each start number. All indices start at zero.

1. Send one line such as `{"edit":30,"start":125}`. Each tooth has three edits, ordered by the replacement digit after skipping the original value. Edit 30 sets tooth 10 to 0.
2. Read a single reply. `passed` is the new bit. A loss or an unsuccessful check of **all** original failures rejects the edit. Only then may you choose a fresh edit. A start may be tested once per edit. Once a failed start passes, test only original passes on that edit.
3. Stop when `done` has a value. A confirmed gain with all old passes gives reward 1 on that last call. Budget exhaustion, no alternatives left or an already perfect wheel scores 0. Illegal requests and unfinished input exit with an error. The judge creates a new log only after a complete run.

For a Python callback, try this simple policy. It takes the first edit and checks for losses first, starting with the passes that have less margin. Then it looks for a gain. If the edit fails, it moves to the next one.

```python
from examples.benchmark import one_sweep

def choose(initial, reply):
    working = set(initial["working"])
    reserve = set(initial["reserve"])
    order = sorted(working - reserve) + sorted(reserve) + sorted(set(range(128)) - working)
    if reply is None:
        return 0, order[0]
    if reply["rejected"]:
        return reply["edit"] + 1, order[0]
    return reply["edit"], order[order.index(reply["start"]) + 1]

data = one_sweep.load()
match = one_sweep.play(data, 421, choose)
print(match.status())
```

On draft 421 this example spent all 128 calls on four attempts without proving a repair. Running it on every draft gave 88 verified repairs in 260,998 calls.

For drafts 0–31, `match.comparison()` after a successful proof reports gains and losses at 20, 5 and 1.25 fs. `same_witness` asks whether the *paid* gain still works with no losses. On draft 2, `league` finds 109. At both shorter steps 101 is the only gain. The later checks never feed back into the match.

## First Check

On 2,048 drafts, [the self-play designer verified 113 repairs](../../docs/first-check.md#did-the-first-check-help) with the default test order. Using the self-play tester’s first checks reduced that to 108.

Use [two submitted answers](../../docs/first-check.md) to guide the repair game. A single design choice goes first. One nominated start per edit goes first too. Omit either priority to see how much difference the other makes. Use the two **answers.jsonl** files from the [nine-task runner](#run-the-nine-additional-tasks). These are practice data.

```sh
game=examples/benchmark/first_check.py
python "$game"
python "$game" --moves moves.jsonl
python "$game" --checks checks.jsonl
python "$game" --moves moves.jsonl --checks checks.jsonl
python "$game" --moves moves.jsonl --checks checks.jsonl --draft 421 --save first-421.json
python examples/benchmark/one_sweep.py check first-421.json
```

Use one JSON object per drawing in any order. For Inspect Design give `id` such as `inspect.designer.0421` and an integer `move`. For Inspect Test use `inspect.tester.0421` and a `checks` list of 48 original passes. A file with a missing response or an illegal nomination cannot play under that name. The ordinary public scorer can still report invalid responses. Add `--reverse` to reverse the fallback order while leaving the two model priorities intact. The evaluator needs only [first_check.py](first_check.py), [one_sweep.py](one_sweep.py) and the saved `sweeps.js` panel.

## Eight Moves

[Replay all eight moves](../../site/README.md#replay-eight-moves) to inspect answers and grades. Finish your blind attempts before opening the viewer.

Design a complete rim in [eight rounds](../../docs/eight-moves.md). Use a fresh terminal in the checkout. This [Python example](eight_moves.py) needs the standard library and the project source. The only report it opens is the starting set.

```sh
export PYTHONPATH=src
game=examples/benchmark/eight_moves.py
python "$game" show 0
python "$game" show 0 00
python "$game" show 0 00 --simultaneous
python "$game" show 0 12 12 12 12 12 12 12 12
```

The first command asks for the two missing digits in `X11031320102002Y`. Choose `00` and the next question becomes `0X103132010200Y0`. In simultaneous mode the second question uses the original first digit, 3. With eight answers the command assembles the final wheel. For instance, the last command produces `1111111122222222`.

### Submit all 120 drawings together

Run this example in a directory where the output names are free. It uses a constant answer to demonstrate the file format. To test a different policy, pass each question batch to it and save the corresponding replies in place of the `--constant` command. Keep the same mode for the whole run.

```sh
(
    set -e
    set -C
    set --
    for turn in 1 2 3 4 5 6 7 8
    do
        python "$game" round "$@" > "questions-$turn.jsonl"
        python "$game" round "$@" --constant 00 > "answers-$turn.jsonl"
        set -- "$@" "answers-$turn.jsonl"
    done
    python "$game" round "$@" > completed.jsonl
)
```

Each question has an `id`, a `drawing` and a `prompt`. Each reply must contain just `id` and `answer`. Copy the complete ID and use a string like `"01"` for the answer. The order of replies within a batch does not matter. The program checks the drawing behind each ID, detects missing and duplicate answers, and installs all eight moves. To test independent choices on the original rim, add `--simultaneous` after every `round`.

Next, [submit the eight batches for scoring](../../docs/score-rims.md). The scorer checks the question behind every ID. It reuses measurements for identical final wheels. The [constant example](../../docs/score-rims.md#check-against-two-known-submissions) should report 9,360 passing starts without new simulations. There’s also an example with one new wheel and a control.

## Two Cuts

After you save a complete answer file, [compare it with the trained teams](../../site/README.md#compare-your-cuts) in the browser. This opens the results, so finish your blind attempts first.

Try an [open gear design problem](../../docs/five-brake-design.md). The gear has a fixed mass, size and set of four tooth shapes. An example is `21X1011122020Y31`. Returning `"21"` puts cut 2 at X and cut 1 at Y. The inspector plays independently and names a starting position where a different answer would have made the biggest improvement. Both players get the same drawing.

To play by hand, [open the editor](../../site/README.md#two-cuts-five-brakes) from a local copy. Save a complete sheet as `test-designer.jsonl` or `test-inspector.jsonl`. Substitute those files in the last two commands below. For the repeating wheel use `repeat` instead of `test`.

These commands run in a source checkout with standard Python. They never load a model or open an answer key.

```sh
export PYTHONPATH=src
game=examples/benchmark/two_cuts.py
python "$game" export two-cuts
python "$game" example test > designer.jsonl
python "$game" example test --inspector > inspector.jsonl
python "$game" validate test designer.jsonl
python "$game" validate test inspector.jsonl --inspector
```

Each question file contains one JSON object per line. Send the `prompt` to a model or use `drawing` directly. Replace each example answer and keep its ID. Order can change. Do not add fields or reuse IDs. The designer submits a two-digit string from `"00"` through `"33"` with neither digit larger than 3. The inspector submits an integer from 0 to 15. A valid submission covers every question on its panel.

* `test` has 480 random drawings. All 7,680 possible wheels are new, even after allowing rotation.
* `repeat` has 120 pairs of editable sites in the same wheel. Keep this transfer score separate. Repeated completions are intentional.

For a prospective comparison, save both question and answer digests before seeing any results. [How the models play](../../docs/brake-players.md) describes the difference between choosing good cuts and inspecting for an avoidable loss.

### Score a pair and check the built-in competitors

```sh
python "$game" score test designer.jsonl --challenge inspector.jsonl
python "$game" replay test league --against fixed
python "$game" verify
```

For the designer, `mean` gives the mean credit per start including failures, `starts` counts starts per wheel surviving all five brakes and `shortfall` measures the gap to the best completion on each drawing. For the inspector, `regret` is the mean avoidable loss it found, `worst` is the highest it could have found and `positive` counts the drawings on which a better cut existed at its chosen opening.

Use `--against supervised`, `--against fixed` or `--against league` to compare the inspectors. Omit the option to see only the designer. The same three names work for the designer, alongside `base`, `zero`, `position`, `constant` and `local`. The `verify` command reconstructs the scores from five launch masks and measured energies, then checks all 17 designers and 36 matchups per panel. The scores are reproducible on open examples. The direct contact tests concern only shortlisted wheels.

### Fit your own rule

```sh
python "$game" practice two-cuts-train
```

The resulting `practice.jsonl` holds 1,920 different training drawings. For each one, `payoffs["21"]` gives the 16 scores for answer `"21"` in opening order, from 0 to 15. Divide by `divisor` to get the mean credit per start at one opening. Average across openings for the designer's score. At a fixed opening, subtract the designer's score there from the best score there to get the inspector's reward. These are interpolated motion results.

### Play Two Cuts in PettingZoo

Start at the repository root with a new output directory. If you just exported the practice file, reuse it and skip the second command.

```sh
uv sync --frozen --extra rl
PYTHONPATH=src .venv/bin/python examples/benchmark/two_cuts.py practice two-cuts-train
```

Save the following as a Python file and run it with the same interpreter, or paste it into `.venv/bin/python`.

```python
from nanollm.workshop.two_cuts_env import DESIGNER, INSPECTOR, TwoCuts

game = TwoCuts("two-cuts-train/practice.jsonl")
obs, info = game.reset(options={"id": "cuts-train-0000"})
print(info[DESIGNER]["drawing"], info[DESIGNER]["actions"][9])
moves = {DESIGNER: 9, INSPECTOR: 0}
_, rewards, terminated, truncated, outcome = game.step(moves)
print(outcome[DESIGNER]["completed"], outcome[DESIGNER]["score"])
print(rewards)
game.close()
```

You should get `3230313002X11Y21`, answer `21` and the completed wheel `3230313002211121`. Its score across all openings is **0.319783546875**. With the default training mixture, the designer earns 0.33702112890625 and the inspector earns 0.126918931640625.

* Use `game.reset(seed=7)` to start a reproducible sequence, then `game.reset()` for the next independent round. The [parallel environment](../../src/nanollm/workshop/two_cuts_env.py) accepts only the 1,920 practice games. It checks the SHA-256 of the complete file.
* Each player sees its own copy of the same 16 site codes. Digits 0 through 3 are fixed cuts, 4 marks X and 5 marks Y. The reset info includes each role’s text prompt. The player acts without seeing the other choice.
* The designer chooses `4 * X + Y`. The inspector chooses an opening from 0 through 15. Both take a single simultaneous step. Look up `score` for the all-opening credit, `local` for the challenged opening and `regret` for the shortfall there relative to the best pair for that opening.
* For a [training round](../../docs/brake-players.md), the designer earns 75% of `score` plus 25% of `local`. The inspector earns 75% of `regret` plus 25% of the average regret over all 16 possible answers at the chosen opening. Sampling from independent policies yields the same expected rewards as the full training game. A learner supplies its own optimizer and any policy penalties.
* Pass `mode="opening"` to the constructor for an unmodified challenge. Rewards then equal `local` and `regret`. Both players can earn positive credit. To compare independent designers, keep using `score`, which gives every opening equal weight.

The practice file is 4,308,480 bytes. On the Spark we checked all 491,520 combinations of drawing, answer and opening in each reward mode. Both roles agreed with the training equations to within 2 × 10⁻¹⁶. With a verified [Five Brakes snapshot](../../docs/five-brake-design.md), `TwoCuts.from_archive(db)` reads the training games and reconstructs the same file in memory.

### Hold the two positions fixed

Check whether your designer's answers suit the other 14 cuts on each wheel. Use the same response files as above with the 480 random test drawings.

```sh
PYTHONPATH=src python examples/benchmark/matched_cuts.py designer.jsonl --inspector inspector.jsonl
```

Read the [exchange tests](../../docs/matched-cuts.md#check-your-own-submission) for the difference between the other three responses and a random assignment. Leave off `--inspector` to check only the design choices.

### Grade a single drawing

In a checkout with NumPy installed, inspect all 16 choices on the [worked example](../../docs/brake-players.md#how-the-two-players-did). These commands read the saved simulation. Omit `--table` for just the proposal and its grade.

```sh
export PYTHONPATH=src
python scripts/workshop/play_brakes.py --check reports/brake-example.json --table
```

To [run your own wheel](../../docs/brake-players.md#try-your-own-two-missing-teeth), supply a drawing and answer or the response from the [public players](https://huggingface.co/nicktitterton/nanollm/tree/brake-players). Keep custom results separate from the two benchmark panels.

[Inspect the saved result in a browser](../../site/README.md#which-cut-wins). The interactive viewer can read an exported run, compare every choice and produce a CSV of the individual launches.

## Three Neighbors

Predict whether a gear will start without a clearance failure. [The study](../../docs/tooth-grades.md) uses three brake ratings, 16 different backgrounds and 32 adjacent triples. The [example](three_neighbors.py) works with the Python standard library in a research checkout.

```sh
export PYTHONPATH=src
tool=examples/benchmark/three_neighbors.py
python "$tool" show 0
python "$tool" export forecasts
python "$tool" export stated-rule --mode rule
```

Give the player only `instructions.txt` and `questions.jsonl` from one of the two directories. The first version shows eight previous examples. The second also states the proposed rule. Use a fresh context for each mode and keep the responses separate. Replace the 16 question marks in each row of `answers.jsonl` with a string of zeroes and ones in the displayed cut order. A one predicts a pass at **both** step sizes. Keep the original IDs and row order.

```sh
python "$tool" check forecasts/answers.jsonl
python "$tool" check stated-rule/answers.jsonl
```

The check validates all 1,536 responses per file. The primary comparison covers the 1,152 cases whose triples were absent from the examples. There are 384 further cases with triples seen in the examples.

Score the same files against both direct runs. Select the matching prompt mode for each submission. Start from the repository root with the environment above.

```sh
python "$tool" score forecasts/answers.jsonl
python "$tool" score stated-rule/answers.jsonl --mode rule
python "$tool" replay base
python "$tool" replay league --mode rule
python "$tool" replay always-pass
python "$tool" replay neighbor
python "$tool" verify
```

The [forecast results](../../docs/tooth-grades.md#did-the-designer-recognize-a-working-launch) distinguish unshown combinations from examples repeated in the prompt. The stored players are `base`, `supervised`, `fixed`, `league`, `always-pass`, `always-fail` and `neighbor`. The last applies the three-site rule directly. The verifier checks the complete record against the reference hashes. These answers are now public, so use the exercise for practice and reproduction.

## Try cross-inspection

Can you find a weakness in three designers with one challenge per drawing? The [cross-inspection exercise](cross_inspection.py) gives you 480 incomplete wheels. As inspector, choose an opening with a large gap between the proposed answer and the best possible repair at that opening. The designer chooses the repair privately. As designer, fill two missing teeth to maximize average credit over all 128 starts, including the failures.

From the repository root, export one question file per role. These commands use the Python standard library and read only the incomplete drawings. The two example submissions always fill both holes with zero or challenge at the position of X.

```sh
export PYTHONPATH=src
task=examples/benchmark/cross_inspection.py
python "$task" export cross-questions
python "$task" example inspector > challenges.jsonl
python "$task" example designer > repairs.jsonl
python "$task" validate inspector challenges.jsonl
python "$task" validate designer repairs.jsonl
```

To create your own submission, send the `prompt` from each question to the player or give your program the 16-character `drawing`. Keep the ID and replace the example answer on each line. Supply exactly 480 answers per role you play. Keep the returned hashes before opening any results.

| Role | Question file | Example answer line |
| --- | --- | --- |
| Inspector | `cross-questions/inspector.jsonl` | `{"id":"cross-inspector-0000","answer":9}` |
| Designer | `cross-questions/designer.jsonl` | `{"id":"cross-designer-0000","answer":"02"}` |

The inspector chooses one integer from 0 through 15. Its opening is the same against all three model families. The designer supplies a string with the digit for X first, then Y. The [comparison](../../docs/cross-inspection.md) uses previously unseen completions for these training runs. Anyone training on this public material should treat it as an exposed exercise.

After saving your submissions, check the built-in matchups and score either role.

```sh
python "$task" verify
python "$task" score inspector challenges.jsonl
python "$task" score designer repairs.jsonl
```

The default model presentation is shuffled. Use `--view standard` or `--view mirrored` for the other two. Your answers always specify physical choices. `mean` is the average regret found by your inspector across the three designers or the average credit earned by your design under uniform openings. In `against`, larger regret favors the inspector. Compare the matched challenges to a random opening averaged over all 16 (`uniform`) and the largest available regret after seeing the repair (`best`). `optimal_positive` counts drawings where a challenge found the greatest avoidable loss and that loss was positive.
