"""Learn a repair lookup table using only Start Repairs training trials.

The learner needs Python 3.11+ and PyArrow. It does not import the benchmark,
the simulator or any model. Give it the public, ungraded Launch prompt export.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from fractions import Fraction
from itertools import groupby
from pathlib import Path

TRAIN = "0812c1f2e7463f326221734e6570df6f83ac9a9a1e899a04556a294a9c7eac50"
PROMPTS = "9e971311db6f73af353668d46aad9e20264c197402efef89528109020ca292f9"


def checked(path, expected):
    # Check the exact public inputs, including the split, before decoding them.
    with path.open("rb") as stream:
        data = stream.read(2_000_000)
    if len(data) == 2_000_000 or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Expected the 1.0 training trials or Launch prompts at {path}")
    return data


def edits(word):
    """The move number is the index in this ordered list of 48 legal changes."""
    return [(i, old, new) for i, old in enumerate(word) for new in "0123" if new != old]


def fit(rows):
    totals = Counter()
    counts = Counter()
    for _, group in groupby(rows, key=lambda row: row["id"]):
        parent, *trials = group
        if parent["action"] != -1:
            raise ValueError("Missing draft")
        original = int(parent["passed"], 16).bit_count()
        for j, (edit, trial) in enumerate(zip(edits(parent["word"]), trials, strict=True)):
            if trial["action"] != j:
                raise ValueError("Expected all 48 trials in action order")
            # If the repair does worse, the player keeps the original gear.
            hits = int(trial["passed"], 16).bit_count()
            totals[edit] += max(0, hits - original)
            counts[edit] += 1
    return totals, counts


def choose(prompt, totals, counts):
    match = re.search(r"^Current cuts by tooth 0 to 15: ([0-3](?: [0-3]){15})$", prompt, re.M)
    if match is None:
        raise ValueError("Missing Launch drawing")
    options = edits(match[1].replace(" ", ""))
    # Exact mean gains. The first action wins any tie.
    means = [Fraction(totals[e], counts[e]) for e in options]
    return max(range(48), key=means.__getitem__)


def learn(train, prompts, destination):
    import pyarrow.parquet as pq

    data = checked(train, TRAIN)
    questions = [json.loads(line) for line in checked(prompts, PROMPTS).splitlines()]
    trials = pq.ParquetFile(io.BytesIO(data)).read(
        columns=["id", "action", "word", "passed"], use_threads=False
    )
    totals, counts = fit(trials.to_pylist())
    replies = [{"id": q["id"], "move": choose(q["prompt"], totals, counts)} for q in questions]
    destination.mkdir()
    with (destination / "table.csv").open("x", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(["tooth", "old", "new", "gains", "trials", "mean"])
        for e in sorted(counts):
            table.writerow([*e, totals[e], counts[e], totals[e] / counts[e]])
    with (destination / "answers.jsonl").open("xb") as out:
        for row in replies:
            out.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
    print(f"Learned {len(counts)} changes. Saved {len(replies)} answers in {destination}.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path, help="Unmodified trials-train.parquet")
    p.add_argument("questions", type=Path, help="Unmodified launch/questions.jsonl")
    p.add_argument("out", type=Path, help="A new directory for the table and answers")
    args = p.parse_args()
    try:
        learn(args.train, args.questions, args.out)
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
