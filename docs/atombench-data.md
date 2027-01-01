# AtomBench questions on AtomPile

Give a player access to the text of a question without access to grading files. This edition has only the prompts, their order and format, integrity information and source credits. Get the [scorer](atombench.md#start-offline) separately. It contains answers and should stay outside the player’s working directory.

## Download the questions

Get the [public atombench tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/atombench) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py atombench
```

For a single split, install [the AtomPile reader](data.md#install-just-the-reader). Use `atompile download atombench --table questions interiors --limit-mb 3` for all 96 interior edits. To use that selection in Python, pass `"artifacts/tables/atombench"` as the path. The following examples use the full edition.

| Split | Rows | Selection | Required field in each reply |
| --- | ---: | --- | --- |
| `original` | 384 | Seven practice events | `answer`, one of A–F |
| `rotated` | 288 | The same design events with reordered letters | `answer`, one of A–F |
| `interiors` | 96 | One of 20 constant-mass exchanges | `move`, integer 0–19 |
| `launch` | 128 | One of 48 single-tooth changes | `move`, integer 0–47 |

**896 prompts cover 608 problems.** The six design events in `rotated` reuse the IDs in `original`. The 96 forecasts appear only once. Keep results per split. Group related drawings together in any uncertainty estimate. These public questions can have prior exposure.

```python
from atompile import benchmark_prompts as reader

db = reader.evidence("artifacts/experiments/atombench")
item = reader.questions(db, "interiors")[0]
print(item["id"], item["prompt"][:60])
```

Give a model just `item["prompt"]`. Start a new conversation for each row. Preserve the original file order. Join the model’s response to the original ID in the evaluation program. Do not show the model previous answers, correction attempts, retrieved files or the other field values. Record the model revision and sampling settings. For practice, finish `original` before `rotated`. Use one submission file for each split. See [the practice response rules](atombench.md#submit-two-answer-files) and [the move format](atombench-transfer.md).

## Check the order

The Parquet rows have the same columns across all splits. `position` counts from zero within a split. `track` and `event` describe the task. `view` distinguishes original and reordered prompts. `response` and `choices` describe the allowed output. `prompt_sha256` covers the exact UTF-8 text.

The [reader](../src/atompile/benchmark_prompts.py) checks all hashes before returning a split. It strips the additional table fields to reconstruct the exact bytes of the scorer’s JSON Lines export. The [packaging test](../tests/test_benchmark_archive.py) fails if generation opens a grading file, a reference answer or a prediction through the AtomBench reader.

```python
from hashlib import sha256
from atompile import benchmark_prompts as reader

db = reader.evidence("artifacts/experiments/atombench")
for split, total in db.counts["questions"].items():
    content = reader.packet(db, split)
    assert len(content.splitlines()) == total
    assert sha256(content).hexdigest() == reader.expected(split)
    print(split, total, len(content))
```

The [Machine Practice edition](practice-tables.md) includes labels and physical outcomes for the first two splits. The [two transfer studies](atombench-transfer.md) have their own measurement records. Keep those tables separate from any prospective run. The experiments used different controls and different physical criteria.

## Rebuild this edition

Use the checkout with [the data environment](../AGENTS.md#checks) and a fresh output directory. The [builder](../src/nanollm/workshop/benchmark_archive.py) calls the same prompt generators as the scorer.

```sh
python scripts/workshop/pack_atombench.py build --folder "$NEW"
python scripts/workshop/pack_atombench.py audit --folder "$NEW" --sha256 "$MANIFEST"
python scripts/workshop/pack_atombench.py audit --folder "$NEW" --sha256 "$MANIFEST" --verify
```

The [original machine designs](../third_party/Diamond_Machine_Parts.LICENSE) are by Tom Moore. New prompts and annotations © 2026 Nick Titterton, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain all source credits when reusing them.

## Nine more tasks

[Download Event Prompts](https://huggingface.co/datasets/nicktitterton/atompile/tree/event-prompts) or use the event runner to create the identical question files. The checked archive manifest SHA-256 is `6a83db33361cd6a832b8a03913442feeacf554d617316aef96ca29597583ccbc`.

The [event runner](../examples/benchmark/README.md#run-the-nine-additional-tasks) takes one submission at a time. **Give the model one prompt and its reply format.** Keep the IDs, grouping columns and timing in the evaluation host. These questions include estimated twists and initial observations that competitors are allowed to use. There are no test answers, player predictions or training targets in these tables.

| Question split | Presentations | What to preserve |
| --- | ---: | --- |
| `torque_bid` | 4 | All seven possible levels for a wheel in the same prompt |
| `torque_forecast` | 28 | One row per load on each of those four wheels |
| `support_repair` · `support_load` | 640 each | All eight views of each matched pair |
| `sign_forecast` · `sign_inspect` | 784 each | Four presentations per wheel |
| `preserve` | 2,048 | One draft per decision |
| `inspect_design` · `inspect_test` | 2,048 each | Keep a draft, its original launches and all proposed edits together |

In each split `position` gives the row order. `case_index` joins rotations of one question. `unit` identifies the group for a paired analysis within the split. `view` is the presentation number starting at zero. Keep the original IDs with the answers. Use the split name with underscores when downloading and replace them with hyphens for the event command.

After downloading, compare one split with the published JSON Lines packet. Run this in a checkout with the data reader installed.

```sh
export PYTHONPATH=src
python scripts/download_tables.py event-prompts --table questions torque_bid --limit-mb 5
python examples/benchmark/events.py export torque-bid runs/torque-original
```

```python
from pathlib import Path
from atompile import event_prompts as reader

db = reader.evidence("artifacts/tables/event-prompts")
packet = reader.packet(db, "torque_bid")
assert packet == Path("runs/torque-original/questions.jsonl").read_bytes()
print(reader.questions(db, "torque_bid")[0]["prompt"])
```

The [builder](../src/nanollm/workshop/event_archive.py) reproduces nine splits from the original task generators. The [reader](../src/atompile/event_prompts.py) checks every index, grouping field and text hash before returning a packet. The nine files total **9,024 calls and 8,810,988 uncompressed JSON Lines bytes**. The compressed download is smaller. The [test](../tests/test_event_archive.py) limits the report files opened during assembly and replay to a list of ten inputs. No model or simulator is needed.

For completed submissions, [Event Results](direct-events.md#compare-single-answers) keeps the model replies, launch outcomes and original scores in a separate edition. Record all decisions on the prompt tables first.
