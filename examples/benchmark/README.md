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

## Cut Walk

[Open the exercise](cut-walk.html) or [save an offline copy](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/cut-walk.html). Starting from `02·05·10·19`, try to get six of the eight twists into the target range in three swaps. See [a worked route](../../docs/cut-walk.md#play-on-one-wheel). Practice uses spring estimates only.

[Take three turns](../../docs/cut-walk.md#give-another-model-a-turn) with the [host script](cut_walk.py). Exchange one carbon path at a time while keeping the same mass. Each observation includes the results so far and the legal next drawings. Test the interface with synthetic pass bits or export the 196-drawing catalog without answers.
