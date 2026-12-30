# Which machine would you choose?

A designer can pass a mechanical requirement and still leave room for a lighter or smaller machine. A model that reads a test report accurately may still be poor at predicting how an unmeasured gear will move. These seven **public practice events** keep those questions separate. Each answer is a single decision among six alternatives. No participant gets a simulator call at answer time.

[Try one of each event](../examples/benchmark/README.md#try-it-yourself) in a browser without opening the predictions. The seven examples are part of the original 384 questions. The form saves decisions in the same format as a model submission.

For the full comparison, start with the [384 questions](../examples/benchmark/questions.jsonl) or the shorter [instructions for entrants](../examples/benchmark/README.md). Each line is a JSON object. Give a player only the prompt. The role is always the designer. The [second file](../examples/benchmark/rotated.jsonl) asks the same design questions after moving the last three rows to the front and reassigning the letters. It measures how often a participant keeps choosing the same physical option.

There is also a [standalone repair question](../examples/assembly/tooth-puzzle.md) using five measured settings. Choose the new cuts yourself, then [check the remaining margin](distant-teeth.md#check-the-practice-problem). It is outside the seven scored events and their fixed question order.

The [AtomPile reader](practice-tables.md) keeps question files separate from measured outcomes and predictions. Its one-player shards let you recover a submission from six letter scores without loading a checkpoint.

[See all seven results](#what-did-the-models-get-right) or [review individual questions](../examples/benchmark/README.md#review-after-an-attempt) after trying the form.

## What counts?

| Event | Cases | Goal | Main measurements |
| --- | ---: | --- | --- |
| [Output](five-loads.md) | 48 | Choose a body and a brake together, under a mass and space limit | Feasibility and best mean torque guaranteed over all required starts, in pN nm |
| [Light](compliance.md) | 48 | From **measured** deflections and recovery, select the lightest compliant pair | Exact best, eligibility and achieved mass in Da |
| [Diameter](small-rim.md) | 48 | Predict which tooth profile and interior will still work at the smallest diameter | Exact best, eligibility and swept follower diameter in Å, then pair mass |
| [Forecast](five-loads.md#which-starts-must-pass) | 96 | Predict a launch status without seeing a trajectory | Six-way accuracy, pass recall, failure recall and probability error |
| [Mount](shims.md) | 48 | Correct an installation with one choice of mounting | All eight starts pass at 5 fs |
| [Repair](rebuild.md) | 48 | Propose one change after a failed draft | Change from the draft at 5 fs, including newly failed starts |
| [Exchange](sectors.md) | 48 | Make a stiffer gear by moving carbon at constant composition | Improved sectors and all-eight wins in the linear spring network |

The three optimization events have an explicit “none” option. Choose it if **none of the other five** qualifies. A correct “none” counts on the decision metric. Only a qualifying machine contributes a torque, mass or diameter. Always report how many machines contributed. Report separately how often a player found a feasible design when one was available. There is no single number across the seven events.

In the first event, a high nominal brake setting can slow or stall the gear. Use the lowest mean opposing torque at any required start and either timestep. In the third event the old teeth are an example. Changing them can alter deflection. The required angular movement is in the direction of the applied torque, measured relative to the first unloaded state. Both gears including hydrogen contribute to the mass. The follower alone undergoes the static load test. Diameters describe swept atom centers.

The forecast outcome uses the 1.25 fs run. An incomplete run gets its recorded stopping reason. A completed run with a motion failure receives that verdict even if it also used excessive energy. Only a motion pass can fail solely on the 80 eV allowance. For binary probability calibration, use the mean squared error between the chance assigned to A and its actual occurrence. Also show how often the player recognized each side of the pass/fail decision. A constant prediction can look convincing if one outcome is common.

For the last three tasks, a designer chooses a physical move before knowing which of the eight starts or sectors will matter. We evaluate all eight. The matched game score gives half credit for the fraction passing and half for passing everything. For repair the draft stays installed unless the proposal passes more starts on a 20 fs screen. Assess the retained machine on the same eight starts at 5 fs. Measure gains and losses separately. Two letters that describe identical installed machines have the same mechanical consequences.

## What was known?

These are **practice questions**, including familiar machines, public scores and prompts some of our models have already answered. We chose the [rules](../configs/machine-practice.json) after the original compliance, lighter-gear, Shims and Sectors results. We had already measured some control launches, the four original diameter controls and the repair drafts. The new Five Loads and Rebuild evaluations were still running, and the new diameter measurements had yet to begin. No scores from those unfinished panels entered question selection.

The [generator](../src/nanollm/workshop/practice_briefs.py) selects by a stable hash of the inputs. All twelve bodies and all eight teeth appear in the launch forecasts. Each of the six slots hosts “none” exactly eight times in each optimization event. The result includes difficult or impossible questions as drawn. The [receipt](../reports/practice-questions.json) fixes both orders and all physical identities. To check the packet from the checkout, run the following command.

```sh
python scripts/workshop/make_practice.py --check \
  --seal 0cae5470beff5c361b679e22690029a0821515550eeaf90b87eb4cc10cff2985
```

The Spark checked all 672 prompt strings with the frozen GPT-OSS tokenizer. They use 217,962 tokens in total, with a maximum of 380 in a 384-token window. The comparison plan includes the unchanged GPT-OSS-120B checkpoint and all three supervised, uniform-opponent and self-play seeds from each of Shims, Rebuild and Sectors. Compare every method across the same questions. The six final-position scores determine the choice. This probes constrained decisions and transfer, with no unrestricted text generation or tool calls.

## What would a scored benchmark need?

Retire these cases from any independent ranking. Make a new set of installations and geometry families that were never in training, prompts, the gallery or development runs. Lock submissions before exposing the measurements. Benchmark generating a new geometry separately from choosing among a few alternatives. A selector that wins every public practice question has yet to demonstrate that it can invent a better machine.

The [benchmark plan](../project-design.md#how-to-compare-current-llms) includes current external models once the scored tasks, providers and costs are agreed. This practice run uses only local project hardware. The elastic and rigid simulations have different assumptions and do not demonstrate operation under combined bending and contact.

## Check the scoring rules

The [offline scorer](../src/atompile/practice.py) runs on Python’s standard library. The [answer builder](../src/nanollm/workshop/practice_results.py) reads the measurements and the three game archives. It recomputes the Five Loads curves from all 7,680 starts, checks that the installation and sector prompts match the archived prompts, and applies each proposed repair to the original coarse screen. The scoring rules were fixed before opening the last measurements.

| Control | How to choose |
| --- | --- |
| First letter | Always A in the displayed order |
| Uniform | Exact expectation over a random letter, independent between presentations. Assign probability 1/6 to a forecast pass. |
| Rule | Take the highest affordable nominal brake, solve the visible cycle limits directly, or assume each new rim still meets the old interior’s criteria. For the remaining events predict a pass, use the standard corrected mounting E, retry with the original A or maximize estimated whole-rim gain minus loss. |
| Best listed | Use the complete measurements. This ceiling can include a correct decision to reject every listed machine. |

The rule chooses a **physical** option, so reordering a menu keeps the original move. The first-letter control always picks a different row on reordering. For the installations, two rows can have exactly the same corrected geometry. We count repeated rows and repeated physical choices separately. For a repair we also count whether the same machine was installed. The acceptance gate can keep the draft for two very different proposals.

The scorer counts a missing, duplicated or invalid response as a miss. It cannot earn an exact choice, successful start or stable decision. An invalid forecast gets the maximum squared probability error of one. A forfeited repair scores zero against the original draft. Its unplayed starts are separate from measured regressions. The achieved physical averages use qualifying submissions only and can be absent. Primary regret on those submissions is the torque shortfall in pN nm, excess mass in Da or excess diameter in Å relative to the best feasible option in that question. Diameter ties can therefore have zero primary regret but different masses.

## The 28 players

Use [one driver](../scripts/workshop/practice_model.py) for the unmodified GPT-OSS-120B and the 27 designer adapters. Each input goes through the frozen first 35 blocks once. All 28 players see that same tensor and score the last position with their own final block. No tester, grade, prompt from a previous turn or explanation enters the request. Use a batch of one throughout. Log the six float32 letter scores before selecting the first maximum. Repeat the entire computation in a fresh process.

The registered checks cover 18,816 decisions and 112,896 scores. Of these decisions, 1,920 pair directly with earlier runs on identical prompts and policies.

| Earlier study | Presentations | Checks per presentation | Test |
| --- | ---: | ---: | --- |
| Shims | 48 | 10 | Measure any change from the original batched score and count changed letters. |
| Rebuild | 48 | 10 | Require exact agreement on every letter score. |
| Sectors | 96 | 10 | Require exact agreement in both orders. |

Each overlap includes the untouched model and all nine designers from the corresponding study. Stored scores enter only after prediction. The [reader](../src/atompile/practice_scores.py) can recover the letters, the pass probabilities for Forecast and the two files for the standalone scorer without Torch. As a worked example we will use `sectors.2731503-league`, the first Sectors self-play seed, regardless of its results.

## Compare on the same problems

The [comparison](../src/atompile/practice_compare.py) reads the exact scores from each submission in both orders. Use one primary measurement per event when describing gains, ties and losses between two players. Use the exact choice for Output, Light, Diameter and Forecast, passing every start for Mount, the change from the draft for Repair, and the game score for Exchange. Compute each difference on the same problem, in the same order, at the same seed. A positive difference favors the first method in a label such as `league-direct`.

- Keep the scores of all 28 players. Also show each training method with three seeds pooled. The 144 answers for a 48-question event are 48 questions seen three times. The comparison with the frozen model repeats the same base answer for each seed.
- For physical averages, pool qualifying submissions before dividing. For example, if one seed found ten working gears and another found just one, each working gear contributes equally to mean mass. Include failed attempts in the qualification count.
- Displayed letters reveal position preferences. For Forecast, show the six-by-six count matrix with true classes in rows, predictions in columns and both in A–F order. Group the predicted chance of passing into five equal intervals, each including its lower edge. The last interval includes one.
- These differences describe the fixed problems. The machines, answer choices and training seeds overlap. Treating each answer as a fresh independent experiment would overstate the evidence.

## How does a base model do?

We added a separate [Inkling 2 Mini Base comparison](../configs/inkling-practice.json) before recording either model’s answers to these practice questions. It uses the unadapted [checkpoint from the original trial](comparison.md). Keep the 28-player GPT-OSS study intact and compare this additional player against unmodified GPT-OSS and the simple rule on exactly the same problems.

The [direct completion](../src/nanollm/workshop/inkling_practice.py) uses the original Problem and Answer headings with the unchanged prompt in between. All 4,032 possible question and letter combinations append exactly one token to the prompt. The 672 prompts use 183,514 Inkling tokens in total. The longest uses 333. Run one at a time with no padding, since the earlier Inkling execution showed [batch sensitivity](../reports/inkling-mask.json).

Retain each of the six final logits after the checkpoint’s normal soft cap. Use the same letter, tie and probability rules as the other entrants. Run the whole study twice on the Spark, recording both passes. The [comparison](../src/atompile/inkling_practice.py) requires agreement before grading. Show each event and both orders separately. This is a comparison of constrained decisions under each model’s own input format. It cannot separate effects of the checkpoint, training method or tokenizer.

## Did Inkling follow an option when it moved?

The [first run](../reports/inkling-practice.json) and [second run](../reports/inkling-practice-replay.json) on the Spark agreed on all 4,032 letter scores. The 672 forward passes took 448.4 and 423.6 seconds respectively, excluding model loading. Identical scores on a single host allow an exact check of what was submitted.

With the last three alternatives moved to the front, a player has to switch A and D, B and E, or C and F to preserve its original row. Here is how Inkling answered before grading.

| Event | Asked in both orders | Same letter | Same original row |
| --- | ---: | ---: | ---: |
| Output | 48 | 19 | 11 |
| Light | 48 | 10 | 21 |
| Diameter | 48 | 6 | 21 |
| Mount | 48 | 48 | 0 |
| Repair | 48 | 48 | 0 |
| Exchange | 48 | 48 | 0 |
| Total | 288 | 179 | 53 |

In Mount, Repair and Exchange the model answered **A on every prompt in both orders**. Some alternative rows can represent the same mounting or leave the same draft installed. The [row check](../tests/test_inkling_record.py) only asks whether it selected the same listed option. The separate Forecast event had one order. Inkling predicted a pass in all 96 cases. The six scores can still express different levels of confidence.

```sh
python scripts/workshop/inkling_practice.py check \
  --seal bc77c448c5f2c1158c72e6ccbeb3dee5cd75bccd8e2fb0d387723d1637390e84
```

This command compares the two records without loading the model or the answers. For new measurements in a checkout without these files use `record` with the [configuration](../configs/inkling-practice.json) hash, then `replay` with the new first-run hash. Supply the directory containing the pinned weights with `--checkpoints`.

## Did GPT-OSS follow the same option?

All 28 GPT-OSS players have submitted answers. The [first run](../reports/practice-players.json) took 1,960 seconds and the [second](../reports/practice-replay.json) 1,941 seconds on the same Spark, including preparation and validation. The two runs produced identical [letter scores](../reports/practice-predictions.json.gz) on all 18,816 decisions. This measures repeatability with a fixed prompt. Reordering the options is a different test.

For the six events with two presentations, the table counts how often a player chose **the same listed option** after it moved three places. The base saw 48 pairs per event. Each fitted row combines three seeds on those same 48 pairs, for 144 decisions per event. A player choosing random letters independently would average 8 and 24 matches respectively.

| Training set and method | Pairs per event | Output | Light | Diameter | Mount | Repair | Exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched GPT-OSS | 48 | 9 | 21 | 35 | 0 | 0 | 0 |
| Shims supervised | 144 | 106 | 66 | 98 | 0 | 13 | 0 |
| Shims uniform opponent | 144 | 96 | 50 | 70 | 0 | 0 | 0 |
| Shims self-play | 144 | 58 | 39 | 57 | 3 | 3 | 0 |
| Rebuild supervised | 144 | 39 | 57 | 77 | 11 | 1 | 0 |
| Rebuild uniform opponent | 144 | 25 | 55 | 85 | 16 | 4 | 0 |
| Rebuild self-play | 144 | 25 | 50 | 88 | 22 | 1 | 0 |
| Sectors supervised | 144 | 6 | 40 | 71 | 11 | 54 | 2 |
| Sectors uniform opponent | 144 | 18 | 30 | 91 | 31 | 2 | 11 |
| Sectors self-play | 144 | 17 | 32 | 91 | 27 | 2 | 10 |

Even on its home event, the Sectors self-play designer followed just **10 of 144** exchanges when the label changed. In contrast, it followed 91 of 144 options in the diameter event. A listed option may be wrong in both orders. Distinct options can lead to the same physical installation. [These counts](../tests/test_practice_submissions.py) need no answers or simulations.

Forecast has one order. **No GPT-OSS player chose “pass” as its most likely class**, across all 2,688 forecasts. Inkling chose it all 96 times. This is a six-class decision with several ways to fail. A probability for the pass class carries more information than the winning letter. The [completed forecast comparison](#recognizing-a-failure) includes class frequencies and probability errors.

On the 1,920 comparisons with recorded training-study predictions, all six logits matched for all 1,440 decisions from Rebuild and Sectors. The old Shims runs used batches. At least one letter score changed in each of those 480 comparisons. The winning letter changed in 28 (5.83%). Compare the [batch experiment](ranking-batches.md).

[Compare two designs as their letters trade places](practice-pairs.md). This uses the scores of all six choices to study three pairs in each question. Pairwise preferences can change even when the winning option stays the same.

### Read a submitted decision before grading

Use a checkout to reconstruct any submission without the model or an answer file. The first byte string below contains a question ID and letter.

```sh
PYTHONPATH=src python - <<'PY'
from atompile import practice_scores as scores
record = "de27942e578a821d3607458b1af3d784008f0e74ce215edbd869fbae06bbbd20"
replay = "ca7891ca35b747fd91120c6a319c7e7a7fbeb5e2fec7b7b1368dbdd4bfcf72a1"
note, data = scores.load(record)
scores.verify_replay(note, record, replay)
rows = scores.questions()
answers = scores.submission(rows, data, "sectors.2731503-league", "original")
print(answers[0])
PY
```

## What did the models get right?

**Sectors self-play helped most on the task it had practiced.** On Exchange the score rose from 0.333 for the unmodified GPT-OSS model to 0.488 for the self-play designers. The simple engineering estimate reached 0.780. On the other two training tasks the small advantages over the base model disappeared when the options moved.

These are the original prompts. The [GPT-OSS comparisons](../reports/practice-scores.json), [Inkling comparison](../reports/inkling-practice-scores.json) and [reference scores](../reports/practice-answers.json) preserve both orders, control results, per-player scores and matched differences. Each trained row pools three seeds answering the same questions. The uniform row gives the exact expectation under a random letter. The best listed row uses all measurements.

| Player | Output | Light | Diameter | Forecast | Mount | Repair gain, pp | Exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 16.7% | 16.7% | 16.7% | 16.7% | 8.0% | +6.2 | 0.359 |
| Rule | 33.3% | 100.0% | 100.0% | 75.0% | 14.6% | +6.1 | 0.780 |
| Best listed | 100.0% | 100.0% | 100.0% | 100.0% | 29.2% | +19.1 | 0.891 |
| GPT-OSS base | 2.1% | 31.3% | 6.3% | 0.0% | 8.3% | +7.3 | 0.333 |
| Inkling base | 29.2% | 41.7% | 18.8% | 75.0% | 8.3% | +6.1 | 0.296 |
| Shims supervised | 2.1% | 25.0% | 13.2% | 16.7% | 14.6% | +2.3 | 0.384 |
| Shims uniform opponent | 2.1% | 16.7% | 13.9% | 22.9% | 14.6% | +2.2 | 0.384 |
| Shims self-play | 2.1% | 21.5% | 13.9% | 22.9% | 12.5% | +4.3 | 0.384 |
| Rebuild supervised | 2.1% | 29.2% | 9.0% | 0.0% | 10.4% | +6.4 | 0.387 |
| Rebuild uniform opponent | 2.1% | 29.2% | 6.9% | 0.0% | 9.0% | +8.3 | 0.329 |
| Rebuild self-play | 2.1% | 29.2% | 5.6% | 0.0% | 9.0% | +7.8 | 0.306 |
| Sectors supervised | 2.1% | 25.7% | 13.9% | 0.0% | 8.3% | +9.3 | 0.434 |
| Sectors uniform opponent | 2.1% | 26.4% | 7.6% | 0.0% | 6.3% | +6.9 | 0.480 |
| Sectors self-play | 2.1% | 25.7% | 6.9% | 0.0% | 9.0% | +6.6 | 0.488 |

Output, Light and Diameter count the exact best option, including a correct refusal on a question with no qualifying gear. Forecast counts the exact class. Mount requires all eight starts. Repair reports the change in game score in percentage points from the draft, including rejected edits. Exchange gives the mean game score from 0 to 1. No overall score is computed. There are 48 questions in each event except Forecast, which has 96.

### Optimal versus usable

Only 16 of the 48 Output problems have a qualifying option. On 15 of those 16, GPT-OSS base selected a working machine. It chose the optimum **once** and never rejected the whole list. Inkling chose a working machine on six of the 16. Twelve of its 14 correct answers were rejections. These two models made different errors, which the exact scores alone conceal.

The rule correctly handled every Light and Diameter problem. For Light it checked the supplied deflections and return limits, then selected the lightest feasible body. For Diameter it assumed that the old interiors retained their classification with smaller teeth. That assumption held across this catalog. [Motion on the same drawings](small-rim.md#did-the-smaller-gears-work-in-motion) gave a very different answer.

### Recognizing a failure

Of 96 starts, **72 passed and 24 failed**. Inkling predicted a pass every time. Every GPT-OSS player predicted some kind of failure every time. Both strategies have 50% balanced accuracy on the binary question. The GPT-OSS base model missed even the specific class on every failure. The six-way accuracy of the Shims self-play rows came from selecting E on every forecast.

The squared probability errors for passing were 0.683 for GPT-OSS base and 0.426 for Inkling, where smaller is better. Assuming every case passes with certainty gives 0.250. As a descriptive check, the observed frequency 0.75 used as a constant gives 0.1875. Computing the last number uses the answers.

### Did learning survive a change in letters?

Compare each self-play family to the unmodified GPT-OSS model on its own training event. Each difference pairs the same physical problem within the same presentation. Shims and Rebuild differences are percentage points. Exchange uses the game score.

| Training and event | Original | Reordered | Better / tied / worse in original order, out of 144 |
| --- | ---: | ---: | ---: |
| Shims on Mount | +4.17 | −5.56 | 15 / 120 / 9 |
| Rebuild on Repair | +0.52 | −6.60 | 25 / 95 / 24 |
| Sectors on Exchange | +0.155 | +0.065 | 49 / 75 / 20 |

On Exchange, self-play beat supervision by 0.0534 in the original order but only 0.0035 in the reordered one. Its gains over a uniform opponent were 0.0082 and 0.0100 respectively. The largest difference here comes from training for this task at all. Against the engineering estimate, self-play lost 65 of 144 paired comparisons, tied 72 and won seven in the original presentation.

See also [what changed when comparing two options directly](practice-pairs.md#which-machines-did-the-models-prefer). These are repeated judgments on familiar mechanisms. For a future evaluation use new machine families and retain a simple baseline, alternative presentation and separate count of missed failures.
