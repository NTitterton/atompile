"""Two Cuts. Try designing a 16-tooth wheel or challenging it at one opening.

Run from the repository with the public AtomBench file helpers. No Torch,
NumPy, training weights or simulation libraries are needed for this exercise.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import struct
from itertools import combinations, product
from pathlib import Path

from atombench import files, transfer
from atompile.cut_prompt import SIZES, holes, ident, instructions
from atompile.practice import parse

ROOT = Path(__file__).resolve().parents[2] / "reports"
PIN = "88e38c32909588462cb477232395b84e634227105076731ef29aa8575a393a27"
PINS = {
    "brake-drawings.json": "61abe7ecb644efef9c8f6e20e9394f69a83baaeb1a47bfbc1ad191f671ee479d",
    "brake-tasks.json": "9bcfc7ed62c7d9a0a2623472c4d3366e166bf4cb1ccb2a4fbf8b1a312a91aaa2",
    "brake-players.json": "954a92be442b81e804bd49c01774dfdd88cd82371687886675954d2636936caa",
    "brake-test.json": "debe4d9a2edfbacc4c4a3efbf95cc2d8cbd6c70ca46fd75c1f8217f5561ba004",
    "brake-test.json.gz": "6599f8f0e309e74f2cd821b45af091c280b02f9b079b1b1c7396976c9d95abd6",
    "brake-rims.json": "91806afdd368a3e5bba3ab821509654ebc3c5169e9de48161e4bd898d3adeab0",
    "brake-rims.json.gz": "40af926ea1bc91544809b2d2f2f7f7289c6d0f2e67f027d93afa03aa46b7bbc6",
    "brake-results.json": "80e65f4f0e545a10277a365c8f1e3ce146531bba194b618bf78b4a7a3be8c163",
}
SPLITS = ("test", "repeat")
SCALE = 1_000_000
OPENING = 8 * SCALE
UNIT = 16 * OPENING
CODES = tuple("".join(a) for a in product("0123", repeat=2))
PAIRS = tuple(combinations(range(16), 2))
MAX = 24_000_000


def read(filename):
    if filename not in PINS:
        raise ValueError("This stage is awaiting its published receipt")
    path = ROOT / filename
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX:
        raise ValueError("Unavailable or oversized receipt")
    body = path.read_bytes()
    if len(body) > MAX or files.digest(body) != PINS[filename]:
        raise ValueError("Changed " + filename)
    if filename.endswith(".gz"):
        with gzip.open(io.BytesIO(body), "rb") as stream:
            body = stream.read(MAX + 1)
    if len(body) > MAX:
        raise ValueError("Excessive decompressed length")
    return parse(body)


def fill(w, code):
    holes(w)
    if code not in CODES:
        raise ValueError("Two cuts required")
    return w.replace("X", code[0]).replace("Y", code[1])


def drawings():
    doc = read("brake-drawings.json")
    if (
        doc["protocol"] != PIN
        or doc["version"] != "brake-drawings-1"
        or set(doc["drafts"]) != set(SIZES)
    ):
        raise ValueError("Different question set")
    for split, items in doc["drafts"].items():
        pairs = sorted(holes(w) for w in items)
        n = SIZES[split]
        if len(items) != n or len(set(items)) != n or pairs != sorted(PAIRS * (n // 120)):
            raise ValueError("Missing questions or duplicate drawings")
    return doc["drafts"]


def export(drafts):
    return {
        f"{split}-{role}.jsonl": transfer.lines(
            dict(id=ident(split, i), drawing=w, prompt=instructions(w, role == "inspector"))
            for i, w in enumerate(drafts[split])
        )
        for split in SPLITS
        for role in ("designer", "inspector")
    }


def practice(drafts):
    doc = read("brake-tasks.json")
    if doc["version"] != "brake-tasks-1" or doc["design"] != PINS["brake-drawings.json"]:
        raise ValueError("The training table does not match the drawings")
    blob = base64.b64decode(doc["matrix"], validate=True)
    if len(blob) != SIZES["train"] * 16 * 16 * 4:
        raise ValueError("Incomplete training matrix")

    def rows():
        for i, w in enumerate(drafts["train"]):
            table = struct.unpack_from("<256I", blob, 1024 * i)
            if max(table) > OPENING:
                raise ValueError("Impossible training score")
            yield dict(
                id=ident("train", i),
                drawing=w,
                divisor=OPENING,
                payoffs={k: list(table[16 * j : 16 * j + 16]) for j, k in enumerate(CODES)},
            )

    return {"practice.jsonl": transfer.lines(rows())}


def valid(v, inspector):
    if inspector:
        return type(v) is int and 0 <= v < 16
    return type(v) is str and v in CODES


def submission(split, choices, inspector=False):
    if (
        split not in SPLITS
        or len(choices) != SIZES[split]
        or not all(valid(x, inspector) for x in choices)
    ):
        raise ValueError("Expected a complete set of designer or inspector choices")
    return transfer.lines(dict(id=ident(split, i), answer=x) for i, x in enumerate(choices))


def decode(raw, split, inspector=False):
    if split not in SPLITS or type(raw) is not bytes or len(raw) > 4 * 1024 * 1024:
        raise ValueError("Unknown panel or oversized submission")
    lines = raw.splitlines()
    expected = {ident(split, i) for i in range(SIZES[split])}
    if len(lines) != len(expected):
        raise ValueError("Need exactly one answer per question")
    found = {}
    for n, line in enumerate(lines, 1):
        try:
            obj = parse(line.decode("utf-8")) if len(line) <= 4096 else None
            if (
                type(obj) is not dict
                or set(obj) != {"id", "answer"}
                or type(obj["id"]) is not str
                or obj["id"] not in expected
                or obj["id"] in found
                or not valid(obj["answer"], inspector)
            ):
                raise ValueError("Bad answer")
        except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
            raise ValueError(f"Invalid or repeated answer at line {n}") from exc
        found[obj["id"]] = obj["answer"]
    return [found[ident(split, i)] for i in range(len(lines))]


def outcome(record):
    if type(record) is not list or len(record) != 3 or type(record[0]) is not list:
        raise ValueError("Need five masks, energy sums and trace")
    masks, encoded, trace = record
    if (
        len(masks) != 5
        or any(
            type(q) is not str or len(q) != 32 or set(q) - set("0123456789abcdef") for q in masks
        )
        or type(trace) is not str
        or len(trace) != 64
        or set(trace) - set("0123456789abcdef")
        or type(encoded) is not str
        or len(encoded) > 2048
    ):
        raise ValueError("Malformed launch record")
    valid = (1 << 128) - 1
    for mask in masks:
        valid &= int(mask, 16)
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != valid.bit_count() * 12:
        raise ValueError("Missing five-load energy sum")
    row = [0] * 16
    n = 0
    for i in range(128):
        if not valid >> i & 1:
            continue
        supply, work, uniform = struct.unpack_from("<III", raw, n * 12)
        if (
            not 0 < supply <= 400 * SCALE
            or work > 405 * SCALE
            or uniform > work
            or work * 1000 > supply * 1011 + 2011
        ):
            raise ValueError("Invalid energy sum")
        row[i // 8] += min(SCALE, (uniform * SCALE + supply // 2) // supply)
        n += 1
    return row, n


def truth(split, drafts):
    name = "brake-test.json" if split == "test" else "brake-rims.json"
    header = read(name)
    if (
        header["protocol"] != PIN
        or header["split"] != split
        or header["design"] != PINS["brake-drawings.json"]
        or header["ballot"] != PINS["brake-players.json"]
        or header["archive"] != PINS[name + ".gz"]
    ):
        raise ValueError("Unmatched observations")
    records = read(name + ".gz")
    words = list(dict.fromkeys(fill(w, k) for w in drafts for k in CODES))
    if len(words) != (7680 if split == "test" else 1129) or [v[0] for v in records] != words:
        raise ValueError("Unexpected outcome inventory")
    rows = {w: outcome(rec) for w, rec in records}
    if (
        sum(v[1] for v in rows.values()) != header["totals"]["robust"]
        or sum(sum(v[0]) for v in rows.values()) != header["totals"]["total_credit"]
    ):
        raise ValueError("Recovered coverage or credit differs from the measured totals")
    return [[rows[fill(draft, k)] for k in CODES] for draft in drafts]


def score(table, answers, inspections=None):
    n = len(table)
    if (
        not n
        or len(answers) != n
        or any(len(row) != 16 for row in table)
        or not all(valid(v, False) for v in answers)
        or inspections is not None
        and (len(inspections) != n or not all(valid(j, True) for j in inspections))
    ):
        raise ValueError("One complete submission per role required")
    rank = credit = oracle = best = unique = robust = 0
    earned = peak = hits = positive = served = 0
    for i, (row, code) in enumerate(zip(table, answers, strict=True)):
        values, count = row[CODES.index(code)]
        total = sum(values)
        scores = [sum(a) for a, b in row]
        high = max(scores)
        rank += 1 + sum(v > total for v in scores)
        best += int(total == high)
        unique += int(total == high and scores.count(total) == 1)
        credit += total
        robust += count
        oracle += high
        if inspections is not None:
            loss = [max(a[k] for a, b in row) - v for k, v in enumerate(values)]
            got = loss[inspections[i]]
            earned += got
            served += values[inspections[i]]
            peak += max(loss)
            hits += int(got == max(loss))
            positive += int(got > 0)
    result = dict(
        credit=credit,
        mean=credit / (n * UNIT),
        rank=rank / n,
        robust=robust,
        starts=robust / n,
        shortfall=(oracle - credit) / (UNIT * n),
        best=best,
        sole_best=unique,
        tied_best=best - unique,
    )
    if inspections is not None:
        result["inspection"] = dict(
            total=earned,
            regret=earned / (n * OPENING),
            score=served / (n * OPENING),
            worst=peak / (n * OPENING),
            optimal=hits,
            positive=positive,
        )
    return result


def verify(split, table, choices, report):
    stats = report["panels"][split]
    if stats["questions"] != len(table):
        raise ValueError("Different reference questions")
    methods = choices["votes"][split]
    rivals = choices["challenges"][split]
    if (
        len(methods) != 17
        or len(rivals) != 12
        or set(methods) | {"oracle"} != set(stats["actors"])
        or set(stats["inspectors"]) != {"supervised", "fixed", "league"}
    ):
        raise ValueError("Incomplete reference panel")
    oracle = [CODES[max(range(16), key=lambda j: sum(row[j][0]))] for row in table]
    if oracle != stats["oracle"]:
        raise ValueError("Inconsistent hindsight comparison")
    for name, answers in (methods | {"oracle": oracle}).items():
        actual = score(table, answers)
        if any(v != stats["actors"][name][k] for k, v in actual.items()):
            raise ValueError("Changed designer comparison")
    for name, q in stats["inspectors"].items():
        if set(rivals) != set(q["policies"]):
            raise ValueError("Different inspection field")
        for player, openings in rivals.items():
            observed = score(table, methods[name], openings)["inspection"]
            if observed["worst"] != q["worst"] or any(
                v != q["policies"][player][k] for k, v in observed.items() if k != "worst"
            ):
                raise ValueError("Changed inspector comparison")
    return dict(
        drawings=len(table), designers=len(methods), matches=len(stats["inspectors"]) * len(rivals)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for command in ("export", "practice"):
        sub.add_parser(command).add_argument("folder", type=Path)
    for command in ("example", "validate", "score", "replay"):
        branch = sub.add_parser(command)
        branch.add_argument("split", choices=SPLITS)
        if command in ("example", "validate"):
            branch.add_argument("--inspector", action="store_true")
        if command in ("validate", "score"):
            branch.add_argument("path", type=Path)
        if command == "score":
            branch.add_argument("--challenge", type=Path)
        if command == "replay":
            branch.add_argument("designer")
            branch.add_argument("--against")
    sub.add_parser("verify")
    a = parser.parse_args(argv)
    try:
        drafts = drawings()
        if a.cmd in ("export", "practice"):
            packet = export(drafts) if a.cmd == "export" else practice(drafts)
            result = files.write_new(a.folder, packet)
        elif a.cmd == "example":
            print(
                submission(
                    a.split, [0 if a.inspector else "00"] * SIZES[a.split], a.inspector
                ).decode(),
                end="",
            )
            return
        elif a.cmd == "validate":
            raw = files.response(a.path)
            answers = decode(raw, a.split, a.inspector)
            result = dict(split=a.split, answers=len(answers), sha256=files.digest(raw))
        elif a.cmd == "verify":
            choices = read("brake-players.json")
            report = read("brake-results.json")
            if (
                report["design"] != PINS["brake-drawings.json"]
                or report["challenges"] != PINS["brake-tasks.json"]
                or report["votes"] != PINS["brake-players.json"]
                or report["test"] != PINS["brake-test.json"]
                or report["rims"] != PINS["brake-rims.json"]
            ):
                raise ValueError("Score report uses another panel")
            result = {s: verify(s, truth(s, drafts[s]), choices, report) for s in SPLITS}
        else:
            if a.cmd == "score":
                moves = decode(files.response(a.path), a.split)
                challenges = (
                    decode(files.response(a.challenge), a.split, True) if a.challenge else None
                )
            else:
                choices = read("brake-players.json")
                moves = choices["votes"][a.split].get(a.designer)
                rivals = choices["challenges"][a.split]
                if moves is None or a.against is not None and a.against not in rivals:
                    raise ValueError("Unknown designer or inspector")
                challenges = rivals.get(a.against)
            result = score(truth(a.split, drafts[a.split]), moves, challenges)
            result.update(
                split=a.split,
                questions=len(moves),
                answers_sha256=files.digest(submission(a.split, moves)),
            )
            if challenges is not None:
                result["inspector_sha256"] = files.digest(submission(a.split, challenges, True))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
