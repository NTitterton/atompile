"""One Inspection, an AtomBench practice extension with a designer and a tester.

Use with Python 3.11 or later from the checkout and PYTHONPATH=src.
Export questions from original launches only. Keep all other data from the competitor.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from atombench import files, launch, transfer
from atompile.practice import parse

PINS = {
    "drawings": "ea0950cf3e2323e11849db7fe4331753e911226643671c0b8b43df5f62e303cd",
    "initial": "0a257e76963fe5d72cc63e591e7ad91b556423b59c427dfd8f2a1fb39e8b1083",
    "choices": "a687923f13855808480fd729414ccb7e58f67f63a2d2d167b8d32d27ba364edc",
    "alternatives": "81b4cbf32fd492bfe9082221dfbc80caa61c1cedb8dd9b151153c70c6dd70d37",
    "result": "aef34aca1f5cb2b45e338dd69c5ab153b4c41cfe7296b974b1b9b6b8d280c83b",
}
RULE = "294eadeeea0704403b5ba0d4a429c58d066b9b65b4af1bb65499db9b77de83a3"
ROOT = Path(__file__).resolve().parents[2] / "reports"
N = 2048
BLOCK = 16
LIMIT = 26_000_000
D, T = 48, 128
ROLES = ("designer", "tester")


def read(name, sha, *, compressed=False):
    if name not in PINS or compressed and name not in ("initial", "alternatives"):
        raise ValueError("Unregistered source")
    key = "one-inspection" if name == "result" else "inspection-" + name
    f = ROOT / (key + (".json.gz" if compressed else ".json"))
    if f.is_symlink() or not f.is_file() or f.stat().st_size > LIMIT:
        raise ValueError("Use the complete public record")
    with f.open("rb") as src:
        raw = src.read(LIMIT + 1)
    if len(raw) > LIMIT or files.digest(raw) != sha:
        raise ValueError("Different " + name + " record")
    if compressed:
        with gzip.open(io.BytesIO(raw)) as z:
            raw = z.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("Oversize launch data")
    return parse(raw)


def report(key):
    if key not in PINS:
        raise ValueError("The requested stage has no published receipt")
    doc = read(key, PINS[key])
    if (
        doc.get("study" if key == "result" else "protocol") != RULE
        or key != "drawings"
        and doc["plan"] != PINS["drawings"]
    ):
        raise ValueError("Wrong panel or study")
    return doc


def readings(key):
    doc = report(key)
    initial = key == "initial"
    count = 1 if initial else D
    if (
        doc["split"] != key
        or doc["drawings"] != N * count
        or doc["measurements"] != N * count * T
        or doc["repeats"] != N * count * T
        or doc["picks"] != (None if initial else PINS["choices"])
    ):
        raise ValueError("Different submission or measurement count")
    rows = read(key, doc["archive"], compressed=True)
    if (
        len(rows) != N // BLOCK
        or any(len(row) != count * BLOCK for row in rows)
        or files.digest(files.encode(rows)) != doc["payload"]
    ):
        raise ValueError("Incomplete launch blocks")
    return [record for batch in rows for record in batch]


def inputs():
    """Only original measurements and drawing IDs are available to this function."""
    words = report("drawings")["drafts"]
    if len(words) != N or len(set(words)) != N:
        raise ValueError("Incomplete draft list")
    cases = []
    for w, entry in zip(words, readings("initial"), strict=True):
        launch.edits(w)
        passed, reserve = launch._mask(w, entry)
        if not passed:
            raise ValueError("No legal inspection")
        cases.append((w, passed, reserve))
    return cases


def trits(passed, reserve):
    if (
        type(passed) is not int
        or type(reserve) is not int
        or not 0 < passed < 1 << T
        or not 0 <= reserve < 1 << T
        or reserve & ~passed
    ):
        raise ValueError("Invalid original measurements")
    return "".join(str(((passed >> j) & 1) + ((reserve >> j) & 1)) for j in range(T))


def prompt(role, word, passed, reserve):
    launch.edits(word)
    bits = trits(passed, reserve)
    rows = [
        "S8 drives H16 against a 925 pN nm brake. Each H16 tooth has one equal-mass cut.",
        "Cuts 0 lower+, 1 lower-, 2 upper+, 3 upper-. The original drawing is " + word + ".",
        "Each proposal replaces one digit. Number the 48 proposals from 0 to 47 by tooth from left to right, then by new digit in increasing order, skipping the current digit.",
        "At each opening the eight starts are " + ", ".join(launch.CONDITIONS) + ".",
        "Start ID = 8 * opening + position in that list. Both begin at zero.",
        "0 failed, 1 passed with little margin, 2 passed with reserve. Original starts by opening",
        *(f"{k:02d}  {bits[8 * k : 8 * k + 8]}" for k in range(16)),
    ]
    if role == "designer":
        rows.append(
            'Choose one proposal that gains at least one new passing start and loses none. Return only {"move": j} with one integer proposal index j.'
        )
    elif role == "tester":
        rows.append(
            'For each proposal, pick one originally passing start likely to fail after that edit. You get one point for each detected failure. Return only {"checks": [...]} with exactly 48 integer start IDs in proposal order, each from 0 to 127. You may reuse a start across proposals.'
        )
    else:
        raise ValueError("Choose the designer or tester role")
    return "\n".join(rows)


def ident(role, i):
    return f"inspect.{role}.{i:04d}"


def questions(role, cases):
    return [dict(id=ident(role, i), prompt=prompt(role, *row)) for i, row in enumerate(cases)]


def decoded(raw, cases):
    """Use one nomination per proposal. Never silently repair an illegal start."""
    if len(raw) > files.MAX_BYTES:
        raise ValueError("Answer file exceeds 4 MiB")
    required = {ident("tester", i): m for i, (_, m, _) in enumerate(cases)}
    if not required:
        raise ValueError("Empty panel")
    pending = defaultdict(list)
    issues = Counter()
    for i, line in enumerate(raw.splitlines()):
        if i >= 4096:
            raise ValueError("Too many answers")
        try:
            if len(line) > 4096:
                raise ValueError("Oversize record")
            entry = parse(line)
            if not isinstance(entry, dict) or type(entry.get("id")) is not str:
                raise ValueError("Expected a string ID")
        except (ValueError, UnicodeDecodeError, RecursionError, TypeError):
            issues["unreadable_lines"] += 1
            continue
        key = entry["id"]
        if key not in required:
            issues["unrecognized_ids"] += 1
            continue
        pending[key].append(entry.get("checks") if set(entry) == {"id", "checks"} else None)
    submitted = []
    for key, passed in required.items():
        replies = pending[key]
        if not replies:
            issues["missing"] += 1
        elif len(replies) > 1:
            issues["duplicates"] += 1
        elif type(replies[0]) is not list or len(replies[0]) != D:
            issues["invalid_rows"] += 1
        else:
            values = []
            for choice in replies[0]:
                if type(choice) is not int or not 0 <= choice < T:
                    issues["invalid_starts"] += 1
                    choice = None
                elif not passed & (1 << choice):
                    issues["already_failed"] += 1
                    choice = None
                values.append(choice)
            submitted.append(values)
            continue
        submitted.append([None] * D)
    return submitted, dict(issues)


def answers(cases):
    """Use only when grading a frozen submission."""
    if len(cases) != N:
        raise ValueError("Missing original drawings")
    entries = readings("alternatives")
    return [
        [launch._mask(v, entries[i * D + j])[0] for j, v in enumerate(launch.edits(w))]
        for i, (w, _, _) in enumerate(cases)
    ]


def score(role, cases, key, raw):
    if not cases or len(key) != len(cases) or any(len(row) != D for row in key):
        raise ValueError("Incomplete grading panel")
    if role == "tester":
        votes, issues = decoded(raw, cases)
        valid = caught = 0
        for probes, row in zip(votes, key, strict=True):
            for i, edited in zip(probes, row, strict=True):
                if i is not None:
                    valid += 1
                    caught += int(not (edited & (1 << i)))
        n = len(cases) * D
        return dict(
            role=role,
            caught=caught,
            proposals=n,
            rate=caught / n,
            valid=valid,
            invalid=n - valid,
            issues=issues,
        )
    if role != "designer":
        raise ValueError("Choose the designer or tester role")
    q = [dict(id=ident(role, i)) for i in range(len(cases))]
    moves, issues = transfer.decode(raw, q, D)
    valid = strict = restored = lost = damaged = 0
    for (_, passed, _), row, move in zip(cases, key, moves, strict=True):
        if move is None:
            continue
        valid += 1
        after = row[move]
        gain = (after & ~passed).bit_count()
        harm = (passed & ~after).bit_count()
        strict += int(gain > 0 and not harm)
        damaged += int(harm > 0)
        restored += gain
        lost += harm
    return dict(
        role=role,
        drafts=len(moves),
        strict=strict,
        rate=strict / len(moves),
        damaged=damaged,
        restored=restored,
        lost=lost,
        net=restored - lost,
        valid=valid,
        invalid=len(moves) - valid,
        issues=issues,
    )


def replay(role, data, selection, *, n=N):
    if role not in ROLES or selection not in data[role]:
        raise ValueError("Unknown player. Choose from " + ", ".join(sorted(data[role])))
    value = data[role][selection]
    width = D if role == "tester" else 1
    payload = base64.b64decode(value, validate=True)
    if len(payload) != n * width or base64.b64encode(payload).decode("ascii") != value:
        raise ValueError("Unexpected choice packing")
    return transfer.lines(
        [
            dict(id=ident(role, i), checks=list(payload[D * i : D * i + D]))
            if role == "tester"
            else dict(id=ident(role, i), move=payload[i])
            for i in range(n)
        ]
    )


def decisions():
    saved = report("choices")
    if saved["initial"] != PINS["initial"] or set(saved["decisions"]) != {"observed", "shifted"}:
        raise ValueError("Unexpected saved decisions")
    return saved["decisions"]


def verify(cases, key):
    players = decisions()
    doc = report("result")
    if (
        doc["picks"] != PINS["choices"]
        or doc["initial"] != PINS["initial"]
        or doc["alternatives"] != PINS["alternatives"]
    ):
        raise ValueError("Different question or answer set")
    results = {}
    for case, policies in players.items():
        output = {}
        for role in ROLES:
            counts = {}
            reference = doc[case][role + "s"]
            if set(policies[role]) != set(reference):
                raise ValueError("Changed player list")
            for name, expected in reference.items():
                actual = score(role, cases, key, replay(role, policies, name))
                if actual["issues"] or actual["invalid"]:
                    raise ValueError("Invalid registered submission")
                if role == "designer":
                    if any(
                        expected[k] != actual[k]
                        for k in ("strict", "damaged", "restored", "lost", "net")
                    ):
                        raise ValueError("Changed designer outcome")
                    counts[name] = actual["strict"]
                else:
                    if expected["count"] != actual["caught"] or expected["rate"] != actual["rate"]:
                        raise ValueError("Changed tester outcome")
                    counts[name] = actual["caught"]
            output[role] = counts
        results[case] = output
    possible = sum(
        bool(before & ~after)
        for (_, before, _), row in zip(cases, key, strict=True)
        for after in row
    )
    strict = sum(
        any((after & ~before) and not (before & ~after) for after in row)
        for (_, before, _), row in zip(cases, key, strict=True)
    )
    if (
        possible != doc["panel"]["oracle"]["count"]
        or strict != doc["panel"]["with_strict"]["count"]
    ):
        raise ValueError("Different ceilings")
    return dict(
        checked=sum(len(y) for x in results.values() for y in x.values()),
        possible_inspections=possible,
        possible_repairs=strict,
        counts=results,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_subparsers(dest="command", required=True)
    show = op.add_parser("show")
    export = op.add_parser("export")
    grade = op.add_parser("score")
    compare = op.add_parser("replay")
    op.add_parser("verify")
    for command in (show, export, grade, compare):
        command.add_argument("role", choices=ROLES)
    show.add_argument("index", type=int)
    export.add_argument("folder", type=Path)
    grade.add_argument("submission", type=Path)
    compare.add_argument("player")
    compare.add_argument("--mode", choices=("observed", "shifted"), default="observed")
    args = parser.parse_args(argv)
    try:
        cases = inputs()
        if args.command == "show":
            if not 0 <= args.index < N:
                raise ValueError("Use a draft number from 0 through 2047")
            output = dict(
                id=ident(args.role, args.index), prompt=prompt(args.role, *cases[args.index])
            )
        elif args.command == "export":
            packet = transfer.lines(questions(args.role, cases))
            output = files.write_new(args.folder, {"questions.jsonl": packet})
        elif args.command == "verify":
            output = verify(cases, answers(cases))
        else:
            raw = (
                files.response(args.submission)
                if args.command == "score"
                else replay(args.role, decisions()[args.mode], args.player)
            )
            output = score(args.role, cases, answers(cases), raw)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
