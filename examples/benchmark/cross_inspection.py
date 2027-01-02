"""Challenge three gear designers or submit repairs against three inspectors.

Question export and validation use only public incomplete drawings.
The optional measurement replay runs with the Python standard library.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
from pathlib import Path

from atombench import files
from atompile.cut_prompt import holes, instructions
from atompile.practice import parse

if __package__:
    from . import two_cuts as game
else:
    import two_cuts as game


ROOT = Path(__file__).resolve().parents[2] / "reports"
N = 480
DRAWINGS = "shuffled-cuts.json"
PLAN = "841de8a1ce2e580d13ada02ae0b9c481eb6578ec2d5135170d5f200323d7620a"
SCORES = {
    "shuffled-gears.json.gz": "f918e1990070c3bd4ea30eee3091d8c0702096df8e76b09d686bc889f4a20720",
    "shuffled-choices.json": "565b99f548840def055ea71bb8cb2a40e9d531bef2259c47c39ac7c38764eec1",
    "separate-choices.json": "d519b594698feafa6b1b0e6dde1d294283e8ac727ca8d2ad15225040b8705c53",
    "cross-inspection.json": "0d5eb6b94f6fc37b20af12613ddc8b6c55bf65b6d2fad30a3df0fa5e72a0f168",
}
ROLES = ("designer", "inspector")
TEAMS = ("original-league", "mixed-league", "separate-league")
VIEWS = ("standard", "shuffled", "mirrored")


def read(name):
    pins = {DRAWINGS: PLAN, **SCORES}
    if name not in pins:
        raise ValueError(
            "Score files will follow both sets of committed choices and the repeat simulations"
        )
    path = ROOT / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > game.MAX:
        raise ValueError("Missing or oversized " + name)
    raw = path.read_bytes()
    if len(raw) > game.MAX or files.digest(raw) != pins[name]:
        raise ValueError("Changed " + name)
    if name.endswith(".gz"):
        with gzip.open(io.BytesIO(raw), "rb") as f:
            raw = f.read(game.MAX + 1)
    if len(raw) > game.MAX:
        raise ValueError("Excessive decompressed length")
    return parse(raw)


def questions():
    rows = read(DRAWINGS)["drawings"]
    if (
        len(rows) != N
        or len(set(rows)) != N
        or [holes(w) for w in rows] != [pair for pair in game.PAIRS for _ in range(4)]
    ):
        raise ValueError("Need all 480 test drawings")
    return rows


def ident(i, role):
    if type(i) is not int or not 0 <= i < N or role not in ROLES:
        raise ValueError("Unknown question")
    return f"cross-{role}-{i:04d}"


def packet(role):
    extra = (
        " Predict the opening that will expose the largest mean avoidable loss against three separately trained "
        "self-play designers. The designers choose repairs without seeing your answer. Use one opening for all three."
        if role == "inspector"
        else ""
    )
    return b"".join(
        files.encode(
            dict(id=ident(i, role), drawing=w, prompt=instructions(w, role == "inspector") + extra)
        )
        + b"\n"
        for i, w in enumerate(questions())
    )


def valid(values, role):
    if (
        role not in ROLES
        or len(values) != N
        or not all(game.valid(v, role == "inspector") for v in values)
    ):
        raise ValueError("Expected 480 physical openings or two-digit pairs")


def submission(values, role):
    valid(values, role)
    return b"".join(
        files.encode(dict(id=ident(i, role), answer=x)) + b"\n" for i, x in enumerate(values)
    )


def decode(raw, role):
    if type(raw) is not bytes or len(raw) > files.MAX_BYTES or role not in ROLES:
        raise ValueError("Expected a bounded answer set and a known role")
    expected = {ident(i, role): i for i in range(N)}
    lines = raw.splitlines()
    if len(lines) != N:
        raise ValueError("Supply one answer per drawing")
    found = {}
    for n, line in enumerate(lines, 1):
        try:
            record = parse(line.decode("utf-8")) if len(line) <= 4096 else None
            if (
                type(record) is not dict
                or set(record) != {"id", "answer"}
                or type(record["id"]) is not str
                or record["id"] not in expected
                or record["id"] in found
                or not game.valid(record["answer"], role == "inspector")
            ):
                raise ValueError("Unexpected answer")
            found[record["id"]] = record["answer"]
        except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
            raise ValueError(f"Invalid or repeated {role} answer at line {n}") from exc
    return [found[ident(i, role)] for i in range(N)]


def example(role):
    values = [holes(w)[0] if role == "inspector" else "00" for w in questions()]
    return submission(values, role)


def truth():
    raw = read("shuffled-gears.json.gz")
    words = [[game.fill(w, c) for c in game.CODES] for w in questions()]
    full = {v for row in words for v in row}
    if (
        len(full) != N * 16
        or set(raw) != full | {"0" * 16}
        or any(set(t) != {"20fs"} for t in raw.values())
    ):
        raise ValueError("Different launch inventory")
    return [[game.outcome(raw[v]["20fs"]) for v in row] for row in words]


def opponents(view):
    if view not in VIEWS:
        raise ValueError("Use an order shared by all three sets of models")
    old = read("shuffled-choices.json")
    new = read("separate-choices.json")
    if old["plan"] != PLAN or new["plan"] != PLAN:
        raise ValueError("Different drawings")
    output = {}
    for role in ROLES:
        choices = old["choices"][view][role]
        groups = {k: choices[k] for k in TEAMS[:2]}
        groups[TEAMS[-1]] = new["choices"][view][role]["league"]
        for k, v in groups.items():
            valid(v, "inspector")
            if role == "designer":
                groups[k] = [game.CODES[i] for i in v]
        output[role] = groups
    return output


def play(table, drawings, checks):
    """Compare a single submission of each role on the same 480 drawings."""
    valid(drawings, "designer")
    valid(checks, "inspector")
    result = game.score(table, drawings, checks)
    info = result.pop("inspection")
    total = worst = found = 0
    for row, cut, y in zip(table, drawings, checks, strict=True):
        chosen = row[game.CODES.index(cut)][0]
        loss = [max(z[j] for z, _ in row) - c for j, c in enumerate(chosen)]
        total += sum(loss)
        maximum = max(loss)
        worst += maximum
        found += int(loss[y] == maximum and maximum > 0)
    return dict(
        design=result,
        inspection=dict(
            total=info["total"],
            mean=info["regret"],
            positive=info["positive"],
            uniform=total / (N * game.UNIT),
            best=worst / (N * game.OPENING),
            optimal_positive=found,
        ),
    )


def score(table, group, values, role):
    valid(values, role)
    if role == "inspector":
        pairs = {k: play(table, group["designer"][k], values) for k in TEAMS}
        records = {k: v["inspection"] for k, v in pairs.items()}
        pooled = sum(row["total"] for row in records.values()) / (N * game.OPENING * len(TEAMS))
        return dict(mean=pooled, against=records)
    pairs = {k: play(table, values, group["inspector"][k]) for k in TEAMS}
    return dict(**pairs[TEAMS[0]]["design"], against={k: v["inspection"] for k, v in pairs.items()})


def verify(table):
    doc = read("cross-inspection.json")
    if doc["plan"] != PLAN:
        raise ValueError("Unmatched transfer panel")
    count = 0
    for view in VIEWS:
        group = opponents(view)
        matrix = doc["views"][view]["matrix"]
        for k, drawings in group["designer"].items():
            for j, checks in group["inspector"].items():
                pair = play(table, drawings, checks)
                a = matrix[k]
                b = a["inspectors"][j]
                out = pair["inspection"]
                if (
                    pair["design"]["credit"] != a["designer_credit"]
                    or any(
                        out[v] != b[v] for v in ("total", "mean", "positive", "optimal_positive")
                    )
                    or any(out[v] != a[v]["mean"] for v in ("uniform", "best"))
                ):
                    raise ValueError("Changed physical choices or challenge scores")
                count += 1
    return dict(matches=count, questions=len(table), choices=len(table) * 16)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("export").add_argument("folder", type=Path)
    for v in ("example", "validate", "score"):
        item = sub.add_parser(v)
        item.add_argument("role", choices=ROLES)
        if v != "example":
            item.add_argument("path", type=Path)
        if v == "score":
            item.add_argument("--view", choices=VIEWS, default="shuffled")
    sub.add_parser("verify")
    a = parser.parse_args(argv)
    try:
        if a.action == "export":
            result = files.write_new(a.folder, {k + ".jsonl": packet(k) for k in ROLES})
        elif a.action == "example":
            print(example(a.role).decode(), end="")
            return
        elif a.action == "verify":
            result = verify(truth())
        else:
            raw = files.response(a.path)
            values = decode(raw, a.role)
            result = dict(
                role=a.role,
                questions=len(values),
                answers_sha256=files.digest(raw),
                questions_sha256=files.digest(packet(a.role)),
            )
            if a.action == "score":
                scores = score(truth(), opponents(a.view), values, a.role)
                result.update(view=a.view, scores=scores)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
