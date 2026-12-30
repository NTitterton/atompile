"""Submission format for one decision per drawing on a fixed, numbered menu."""

from __future__ import annotations

from collections import Counter, defaultdict

from atompile.practice import parse

from .files import encode

ANSWERS = {"original": "answers.jsonl"}


def normalize(reply, question, width):
    move = None
    if isinstance(reply, dict) and set(reply) == {"move"}:
        value = reply["move"]
        if type(value) is int and 0 <= value < width:
            move = value
    return {"id": question["id"], "move": move}


def decode(raw, questions, width):
    if len(raw) > 4 * 1024**2:
        raise ValueError("Answer file exceeds 4 MiB")
    index = {q["id"]: q for q in questions}
    if not index or len(index) != len(questions) or type(width) is not int or width < 2:
        raise ValueError("Expected unique questions and a choice of actions")
    pending = defaultdict(list)
    issues = Counter()
    for i, line in enumerate(raw.splitlines()):
        if i >= 4096:
            raise ValueError("Too many lines")
        try:
            if len(line) > 4096:
                raise ValueError("Oversized answer")
            entry = parse(line)
            if not isinstance(entry, dict) or type(entry.get("id")) is not str:
                raise ValueError("Unusable ID")
        except (ValueError, UnicodeDecodeError, RecursionError, TypeError):
            issues["unreadable_lines"] += 1
            continue
        key = entry.pop("id")
        if key not in index:
            issues["unrecognized_ids"] += 1
        else:
            pending[key].append(normalize(entry, index[key], width)["move"])
    choices = []
    for name in index:
        values = pending[name]
        choice = None
        if not values:
            issues["missing"] += 1
        elif len(values) != 1:
            issues["duplicates"] += 1
        elif values[0] is None:
            issues["invalid"] += 1
        else:
            choice = values[0]
        choices.append(choice)
    return choices, dict(issues)


def submit(questions, moves, width):
    raw = b"".join(
        encode(dict(id=q["id"], move=m)) + b"\n" for q, m in zip(questions, moves, strict=True)
    )
    decoded, issues = decode(raw, questions, width)
    if issues or decoded != list(moves):
        raise ValueError("Expected exactly one legal action per drawing")
    return raw


def lines(rows):
    return b"".join(encode(q) + b"\n" for q in rows)
