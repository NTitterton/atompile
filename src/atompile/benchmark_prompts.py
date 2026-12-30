"""AtomBench prompt-only tables. The reader needs neither labels nor player logs."""

from __future__ import annotations

import re

from atombench import files, interiors, launch, transfer

from . import guide, tables
from . import practice_tables as earlier
from .snapshot import Snapshot

NAME = "atombench"
DIRECTORY = tables.DEFAULT / NAME
NEW = {interiors.NAME: interiors, launch.NAME: launch}
COUNTS = dict(questions={**earlier.N, **{k: game.N for k, game in NEW.items()}})
COLUMNS = (
    "id",
    "prompt",
    "track",
    "event",
    "view",
    "position",
    "response",
    "choices",
    "prompt_sha256",
)


def expected(split):
    if split in earlier.QUESTIONS:
        return earlier.QUESTIONS[split]
    if split not in NEW:
        raise ValueError("Choose original, rotated, interiors or launch")
    return NEW[split].PACKET


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get(NAME, {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Supply a trusted AtomBench manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected AtomBench inventory")
    return db


def fields(split, row, i):
    """Annotate a public prompt. Keep the exact text including spaces and line breaks."""
    expected(split)
    game = NEW.get(split)
    task = split if game else "practice"
    prompt = row["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    return dict(
        id=row["id"],
        prompt=prompt,
        track=task,
        event=task if game else row["event"],
        view="original" if game else split,
        position=i,
        response="move" if game else "answer",
        choices=game.WIDTH if game else 6,
        prompt_sha256=files.digest(prompt.encode()),
    )


def recover(split, records):
    """Verify row order, prompt hashes and completeness against the pre-grading packets."""
    pin = expected(split)
    result = []
    for i, row in enumerate(records):
        if not isinstance(row, dict) or set(row) != set(COLUMNS):
            raise ValueError("Different question columns")
        if (
            type(row["position"]) is not int
            or type(row["choices"]) is not int
            or row != fields(split, row, i)
        ):
            raise ValueError("Unknown or changed question metadata")
        item = dict(id=row["id"], prompt=row["prompt"])
        if split in earlier.QUESTIONS:
            item.update(event=row["event"], view=split)
        result.append(item)
    if len(result) != COUNTS["questions"][split] or files.digest(lines(split, result)) != pin:
        raise ValueError("Changed prompts or order")
    return result


def lines(split, items):
    expected(split)
    return (transfer.lines if split in NEW else earlier.jsonl)(items)


def questions(db, split="original"):
    """Return the original dictionaries in order, checking the entire split first."""
    expected(split)
    return recover(split, earlier.records(db, "questions", split))


def packet(db, split="original"):
    """Reproduce the exact UTF-8 question file emitted by AtomBench."""
    return lines(split, questions(db, split))
