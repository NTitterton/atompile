# AtomBench

**Which design delivers the most torque on the worst start? How much mass can you remove if a gear still has to spring back?** AtomBench lets a person, a model or a rule make the same decision and checks it against measured simulations.

[Prompt-only dataset](atombench-data.md) · [Play in a browser](../examples/benchmark/README.md#try-it-yourself) · [What the measurements mean](machine-practice.md#what-counts) · [Run your model](#run-your-model) · [Transfer tests](atombench-transfer.md) · [See the results](machine-practice.md#what-did-the-models-get-right)

**Want to run a new model on gear repairs and load forecasts?** The [additional tasks](../examples/benchmark/README.md#run-the-nine-additional-tasks) use one model interface for nine separate grades. Try the four bids first. You can inspect a sealed run before the answers are available.

## Start offline

Use [the 1.0.0 download](release-1.0.md#try-the-benchmark) with Python 3.11–3.13 and the standard library, or build it from a checkout with the first command below. Afterward the file works from any directory.

```sh
python scripts/build_atombench.py atombench.pyz
python atombench.pyz --version
python atombench.pyz show output.000
python atombench.pyz export my-questions
```

The nanoLLM wheel includes the same program as `atombench`. Substitute `python atombench.pyz` for `atombench` below if using the single file. To work directly from a checkout without installing anything, set `PYTHONPATH=src` and use `python -m atombench`.

Open `my-questions/practice.html` to play locally. For a model, read `questions.jsonl` and then `rotated.jsonl`. The export contains the prompts, instructions and CAD notice. Keep the program and review files separate from the entrant because they contain the answers. Give the model **only the prompt field**.

## Seven public practice events

| Event | Cases | What counts | What else to check |
| --- | ---: | --- | --- |
| Output | 48 | Best guaranteed mean torque within the mass and size limits | Feasibility, pN nm, power and input energy |
| Light | 48 | Lowest mass among pairs meeting the measured flex and return limits | Qualifying pairs and mass in Da |
| Diameter | 48 | Smallest qualifying follower, then lowest mass | Swept diameter in Å and mass |
| Forecast | 96 | Correct status for one launch | Pass and failure recall, balanced accuracy and probability error |
| Mount | 48 | All eight starts pass after a mounting change | Fraction of starts passed |
| Repair | 48 | Gain in service score after a screened edit | New passes, new failures and retained drafts |
| Exchange | 48 | Service score of one material exchange | Perfect starts and fraction passed |

The service score gives half the credit for passing every start and half in proportion to the starts passed. An unavailable solution can make declining every design the best answer. Physical averages use qualifying submissions only. Read their counts as well. A forecast can get 75% of six-way answers right by always predicting a pass here. That predictor misses **every failure**.

Each of the 384 questions is public. The 288 design questions also appear with the options reordered. Compare each score in both orders and check **Same move**, the fraction of questions where both answers are valid and name the same physical action. A change in letter can preserve the same machine. The 672 prompts do not give 672 independent machines. Keep the seven measurements separate. No overall score rewards choosing an arbitrary exchange rate between torque, mass and reliability.

The original participants used public and overlapping research tasks. Use these questions for practice, regression testing and comparisons with the saved players. The [new tooth patterns](launch-repair.md#which-drawings-can-the-model-see) and [unfamiliar gear interiors](bounded-chains.md#what-changes-in-the-test) have their own splits and scoring rules. They measure transfers that the public questions cannot establish. Once exposed, none of these problems is a blind exam for a later model.

For the transfer tests, use `atombench interiors show spiral.000` to [move a carbon chain](atombench-transfer.md#try-one-wheel-offline) or `atombench launch show launch.000` to [change one tooth](atombench-transfer.md#try-one-repair-offline). These prompts use numbered moves. The letter format below is for practice only.

## Submit two answer files

Answer each prompt independently, once, in published order. No examples, simulator calls, correction passes or feedback. Each JSON Lines row must give the original ID and one displayed letter A–F. Only Forecast allows a probability, always for **passing**. If omitted it is one for A and zero otherwise. These examples show the format with arbitrary choices.

```jsonl
{"id":"output.000","answer":"A"}
{"id":"forecast.000","answer":"E","probability":0.3}
```

```sh
atombench score my-original.jsonl
atombench score my-original.jsonl --rotated my-rotated.jsonl --strict --json
```

Missing, invalid and duplicated IDs cannot earn credit. Malformed rows, extra fields and unrecognized IDs appear in `issues`. With `--strict` the scorer still prints the results and exits with status 1 if there are issues. File and command errors exit with status 2. Each file is limited to 4 MiB and 4,096 lines.

## Run your model

To check sensitivity to the answer letters, [give every option a turn in every position](six-orders.md#test-a-model-with-all-six-orders). This separate comparison uses six calls per question and needs a score for each of the six letters. It produces an original-order file compatible with the 1.0 grader.

The runner makes one request at a time at batch size one, original order first. It adds no tools, examples or conversation history. Configure your adapter to start a new context for every prompt, set a timeout and disable automatic retries. It is responsible for the model call. The benchmark sends nothing to a provider on its own.

This working example runs the first-letter control with the installed wheel. Change the callback and settings to evaluate a model. Record any template, padding, quantization, decoding, seed and token limits in the metadata. Supply the exact base revision and, if applicable, the adapter revision. Keep credentials out of this record. Use `None` for an unknown cost.

```python
from atombench import runner

def answer(prompt):
    return {"answer": "A"}

runner.collect("first-run", answer, runner.EXAMPLE)
```

Use a new directory for every run. Inspect the recorded times and scores after both orders are complete.

```sh
atombench inspect first-run
atombench inspect first-run --json
```

For other languages or an isolated model process, run `atombench settings > settings.json` and edit the example. Have the caller start `atombench run my-run --settings settings.json` with pipes. Read one UTF-8 JSON line from its standard output, with the single field `prompt`. Write one UTF-8 JSON object ending in a newline to its standard input and flush. Use `{"answer":"A"}` or, for a forecast, for example `{"answer":"C","probability":0.25}`. Omit the ID. The runner supplies it. Repeat until the program exits.

A malformed reply becomes an invalid answer with no retry. A stream that closes early, lacks a final newline or exceeds 4,096 bytes for a reply stops the run. The directory preserves the completed rows. A complete run contains `answers.jsonl`, `reordered.jsonl`, `timing.jsonl` and `run.json`. The last file records UTC timestamps, operator settings and SHA-256 digests. The inspector checks every prompt, answer and order before grading. Elapsed times include the adapter and transport. Local consistency checks cannot attest to the model identity, price or use of tools.

## Audit the comparison

The following commands reveal results. Use them after a submission.

```sh
atombench verify
atombench list
atombench board
atombench replay base
atombench replay sectors.2731503-league --save example
atombench score example/answers.jsonl --rotated example/reordered.jsonl
atombench control rule
atombench explain output.000 --rotated
atombench review my-review
```

`base` is the frozen GPT-OSS-120B model. The 27 adapters cover three tasks, three seeds and three methods. The methods are supervision, reinforcement against a fixed distribution and self-play. `inkling` is the separate Inkling 2 Mini Base trial. These are saved decisions. No new inference takes place. `first` chooses A, `uniform` is an exact random expectation, `rule` is an engineering baseline and `oracle` is the best listed outcome with hindsight.

Verification checks the frozen scoring implementation and [input digests](../src/atombench/pins.py). It reconstructs the GPT-OSS choices from all 112,896 stored letter scores, reads both published Inkling submissions and reproduces all 19,488 decisions against the [original](../reports/practice-scores.json) and [additional](../reports/inkling-practice-scores.json) results. Open `my-review/review.html` to examine all alternatives in a browser. The [AtomPile tables](practice-tables.md) let you study predictions and measured outcomes separately.

## Attribution

New questions, decisions and measurements © 2026 Nick Titterton, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [code](../LICENSE) is MIT licensed. The gears derive from [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) by Tom Moore. Retain the [original notice](../third_party/Diamond_Machine_Parts.LICENSE). These are simulations with distinct physical approximations. A test of a flexible part in isolation cannot certify a running transmission.
