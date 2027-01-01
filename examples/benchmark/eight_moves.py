"""Play all eight decisions on the public whole-rim task, without running a simulator."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

from atompile.cut_prompt import instructions
from atompile.practice import parse

ROOT = Path(__file__).resolve().parents[2] / "reports"
PLAN = "09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051"
PROTOCOL = "441e15faa8e47c70b5fc18de8f2fa156d4f6569ee6c37495c81f1d18bb17ee8d"
N = 120
TURNS = 8
DIGITS = set("0123")
LIMIT = 1_000_000


def bytes_for(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Expected a regular file within the size limit")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Input too long")
    return data


def drawings():
    raw = bytes_for(ROOT / "eight-drawings.json", LIMIT)
    if hashlib.sha256(raw).hexdigest() != PLAN:
        raise ValueError("Changed starting wheels")
    report = parse(raw)
    rows = report["drawings"]
    if report["version"] != "eight-drawings-1" or report["protocol"] != PROTOCOL or len(rows) != N:
        raise ValueError("Unexpected drawing plan")
    for i, row in enumerate(rows):
        if (
            row["index"] != i
            or len(row["initial"]) != 16
            or set(row["initial"]) - DIGITS
            or len(row["sites"]) != TURNS
            or sorted(x for pair in row["sites"] for x in pair) != list(range(16))
        ):
            raise ValueError("Missing or invalid sites")
    for j in range(TURNS):
        if sorted(tuple(row["sites"][j]) for row in rows) != list(combinations(range(16), 2)):
            raise ValueError("Incorrect schedule")
    return rows


def answer(code):
    if type(code) is not str or len(code) != 2 or set(code) - DIGITS:
        raise ValueError("Enter two cut digits from 0 to 3, for example 01")
    return code


def frame(row, actions):
    if type(actions) not in (list, tuple) or len(actions) > TURNS:
        raise ValueError("Eight moves complete the wheel")
    wheel = list(row["initial"])
    for j, code in enumerate(actions):
        x, y = row["sites"][j]
        wheel[x], wheel[y] = answer(code)
    return "".join(wheel)


def query(row, actions, simultaneous=False):
    """Give a policy a masked drawing, never the original digits under X and Y."""
    current = frame(row, actions)
    j = len(actions)
    if j == TURNS:
        raise ValueError("This wheel is complete")
    x, y = row["sites"][j]
    chars = list(row["initial"] if simultaneous else current)
    chars[x] = "X"
    chars[y] = "Y"
    word = "".join(chars)
    tag = hashlib.sha256(word.encode("ascii")).hexdigest()[:16]
    ident = f"eight-{row['index']:03d}-{j + 1}-{tag}"
    return dict(id=ident, drawing=word, prompt=instructions(word))


def responses(raw, questions):
    if (
        type(raw) is not bytes
        or len(raw) > LIMIT
        or len(questions) != N
        or len(raw.splitlines()) != N
    ):
        raise ValueError("Provide one JSON line for each of the 120 questions")
    expected = {q["id"] for q in questions}
    if len(expected) != N:
        raise ValueError("Repeated question")
    found = {}
    for i, line in enumerate(raw.splitlines(), 1):
        try:
            item = parse(line) if len(line) <= 4096 else None
            if (
                type(item) is not dict
                or set(item) != {"id", "answer"}
                or type(item["id"]) is not str
                or item["id"] not in expected
                or item["id"] in found
            ):
                raise ValueError("Changed or stale question ID")
            found[item["id"]] = answer(item["answer"])
        except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
            raise ValueError(f"Invalid or repeated answer on line {i}") from exc
    return [found[q["id"]] for q in questions]


def advance(rows, submissions, simultaneous=False):
    if len(rows) != N or len(submissions) > TURNS:
        raise ValueError("Use 120 wheels and at most eight batch files")
    edits = [[] for _ in rows]

    def prompts():
        return [query(r, a, simultaneous) for r, a in zip(rows, edits, strict=True)]

    for path in submissions:
        codes = responses(bytes_for(path, LIMIT), prompts())
        for a, c in zip(edits, codes, strict=True):
            a.append(c)
    if len(submissions) < TURNS:
        return prompts()
    return [
        dict(index=i, actions=a, final=frame(row, a))
        for i, (row, a) in enumerate(zip(rows, edits, strict=True))
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser(
        "show", help="Show one question, or the final drawing after eight moves"
    )
    one.add_argument("index", type=int)
    one.add_argument("answers", nargs="*")
    batch = commands.add_parser(
        "round", help="Read earlier answers and print the next batch as JSON Lines"
    )
    batch.add_argument("files", type=Path, nargs="*")
    batch.add_argument("--constant", help="Print example replies with this two-digit choice")
    for command in (one, batch):
        command.add_argument(
            "--simultaneous", action="store_true", help="Ask each question on the original drawing"
        )
    a = parser.parse_args(argv)
    try:
        rows = drawings()
        if a.command == "show":
            if not 0 <= a.index < N:
                raise ValueError("Choose a drawing from 0 to 119")
            row = rows[a.index]
            result = (
                dict(index=a.index, actions=a.answers, final=frame(row, a.answers))
                if len(a.answers) == TURNS
                else query(row, a.answers, a.simultaneous)
            )
            print(json.dumps(result, indent=2))
            return
        items = advance(rows, a.files, a.simultaneous)
        if a.constant is not None:
            if len(a.files) == TURNS:
                raise ValueError("There is no ninth move")
            code = answer(a.constant)
            items = [dict(id=q["id"], answer=code) for q in items]
        for item in items:
            print(json.dumps(item, separators=(",", ":")))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
