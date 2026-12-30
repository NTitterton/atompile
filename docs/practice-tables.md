# Try the public practice events from AtomPile

Choose the lightest compliant gear, predict a launch or maximize guaranteed output at a fixed mass. All seven [practice events](machine-practice.md#what-counts) use the same submission format. Their physical scores have different meanings.

The questions and model submissions are [also accessible in the checkout](../examples/benchmark/README.md). The [AtomPile edition](https://huggingface.co/datasets/nicktitterton/atompile/tree/machine-practice) includes the checked scores and measurements. For a blind try, open the [offline form](../examples/benchmark/README.md#try-it-yourself) first.

## Download only the questions

Use the [reader installation](data.md#install-just-the-reader) from the repository root. Use `scripts/download_tables.py` with the name of the table. This path keeps answers, other players’ choices and measured outcomes in separate files. The complete download includes those files.

```sh
python scripts/download_tables.py machine-practice --table questions original
```

```python
from atompile import practice_tables as practice

db = practice.evidence()
rows = practice.questions(db)
print(rows[0]["prompt"])
assert len(rows) == 384
```

Give your model just the prompt for a single turn. The role is always the designer. Use the displayed letter for your answer. A letter describes a choice only within a specific question and order. To obtain the entire original question file as bytes, use `practice.jsonl(rows)`.

After saving your submission, use `--table questions rotated` and `practice.questions(db, "rotated")` to read the second order. It contains the same 288 design questions. There is no second order for the 96 forecasting questions. Work on this file without showing any earlier decisions to the model.

## Score a submission

Download the answer table **after** recording your decisions. These commands use the earlier import and manifest. The example reads the two files exported by the practice form.

```sh
python scripts/download_tables.py machine-practice --table answers practice
```

```python
from pathlib import Path

first = Path("my-original.jsonl").read_bytes()
second = Path("my-rotated.jsonl").read_bytes()
result = practice.evaluate(db, first, second)
print(result["issues"])
print(result["original"]["output"])
print(result["original"]["forecast"])
```

One file suffices for the primary score. Omit the second input in that case. Missing and invalid answers still count in the denominator. A forecast can include the probability of a passing launch in the range 0 to 1, regardless of the chosen letter.

The `answers` rows list every best letter under each ordering, including ties. The original and rotated letter lists can differ. The field `item_json` contains the physical key for the [same scorer](../src/atompile/practice.py) as the standalone command.

## Why was a choice rejected?

```sh
python scripts/download_tables.py machine-practice --table options practice
```

```python
for row in practice.records(db, "options", "practice", take=6):
    print(row["id"], row["original"], row["rotated"], row["mass_Da"],
          row["within_budget"], row["passing"], row["starts"], row["floor_pN_nm"])
```

Each of the 384 questions has six rows in the original order. A missing reading is null. In the three optimization events, a correct answer of “none” has `optimal` true and `qualified` false. For the Output event, inspect both the mass budget and the number of starts passing at both timesteps. A high nominal brake rating does not guarantee transmission. Compare actual torque, minimum power and peak input energy only among eligible proposals.

For Diameter look at `cycle` to distinguish a failed test from an unresolved one. The Forecast row with `optimal` true gives the recorded launch outcome. For Mount, Repair and Exchange, `passed` records eight binary outcomes for the installed machine or carbon exchange. Use `item_json` to recover the draft and screening outcomes for Repair.

## Replay one player without loading weights

Each player has one file per question order. Start with unmodified GPT-OSS. Transfer only its original decisions by selecting rows 0 through 383.

```sh
python scripts/download_tables.py machine-practice --table decisions original --take 384
```

```python
base = practice.replies(db, "base")
print(practice.evaluate(db, base)["original"]["light"])
print(practice.window("inkling", "rotated"))
```

`practice.PLAYERS` gives the exact 29 names. The last line requests no files. Its result gives the arguments for a different player and order. For Inkling use `--table decisions rotated --offset 8064 --take 288`. The six scores in `logits` are restricted to A through F. They do not describe a free response. The probabilities for the launch questions come from those same six scores.

The 27 trained policies share one underlying checkpoint with the GPT-OSS control. Several have already seen the same machines and some prompts. Treat the questions as practice and the models as related. Keep the two orders of each question together when studying stability. See [common tasks and overlaps](machine-practice.md#what-was-known) and [pairwise comparisons](practice-pairs.md).

## Rebuild from the public reports

The [builder](../src/nanollm/workshop/practice_archive.py) compares both inference passes, restores each displayed answer, rebuilds every event score and checks the paired difference between the two base checkpoints. To build a fresh archive, set aside the dataset and audit receipts first. The final two lines check an existing archive using the trusted receipt.

```sh
script=scripts/workshop/pack_practice.py
python "$script" build
pin=$(python -c 'import json; print(json.load(open("reports/machine-practice-dataset.json"))["sha256"])')
python "$script" audit --sha256 "$pin"

pin=$(python -c 'import json; print(json.load(open("reports/machine-practice-dataset.json"))["sha256"])')
python scripts/workshop/pack_practice.py audit --verify --sha256 "$pin"
```
