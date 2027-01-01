"""Play Paired Supports from a checkout with the standard library and AtomBench.

Give competitors only the exported questions. Evaluate each question separately.
Keep all four presentations of each damaged drawing in the same split.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from atombench import files, transfer
from atompile.practice import parse

ROOT = Path(__file__).resolve().parents[2] / "reports"
RULE = "2333f92f12b1dd532c0b087cd5a8b53dd08d0712b7d3cbf977541c5a4fe98a54"
PINS = {
    "support-questions": "24a4f7c50bcf60217502b6d297789fd617f60edabf608f4c4ca8b6053c9ef1d2",
    "support-choices": "eacb2974fbcc29f771734aecd6cd7a69e418060f22c4db00b8ade0ea2fd24c29",
    "paired-supports": "82b7d17c238722d136f00fac19061462735bfb06c67eee86c567bc287d4e7c99",
}
LIMIT = 3_000_000
TICKS = 100_000_000
LETTERS = "ABCD"
INDICES = range(4)
TRACKS = {"repair": "choice", "challenge": "axes"}


def read(name):
    if name not in PINS:
        raise ValueError("Scores are pending for this exercise")
    path = ROOT / (name + ".json")
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Missing or unexpected benchmark receipt")
    with path.open("rb") as handle:
        body = handle.read(LIMIT + 1)
    if len(body) > LIMIT or files.digest(body) != PINS[name]:
        raise ValueError("Different " + name)
    return parse(body)


def inputs():
    doc = read("support-questions")
    rows = doc["panels"]["test"]
    if (
        doc["version"] != "support-questions-1"
        or doc["protocol"] != RULE
        or doc["axes"] != ["04", "15", "26", "37"]
        or not 4 <= len(rows) <= 192
        or len(rows) % 4
    ):
        raise ValueError("Wrong repair panel")
    for i, row in enumerate(rows):
        data = row["inputs"]
        paths = data["cuts"] + data["fills"]
        if (
            set(row) != {"id", "inputs", "menu", "removed"}
            or row["id"] != f"test-{i // 2:03d}-{i % 2}"
            or 15 not in row["removed"]
            or len(row["menu"]) != 4
            or len(set(row["menu"])) != 4
            or row["menu"] != rows[i ^ 1]["menu"]
            or set(data) != {"cuts", "fills", "twists_udeg"}
            or len(data["twists_udeg"]) != 8
            or any(type(t) is not int or t <= 0 for t in data["twists_udeg"])
            or len(data["cuts"]) != 5
            or len(data["fills"]) != 4
            or any(len(v) != 5 or any(type(a) is not int for a in v) for v in paths)
            or any(v[0] != 8 for v in data["fills"])
            or sum(v[0] for v in data["cuts"]) != 32
        ):
            raise ValueError("Wrong repair inputs")
    return rows


def order(shift):
    if type(shift) is not int or shift not in INDICES:
        raise ValueError("Expected shift 0 to 3")
    return [(shift + j) % 4 for j in INDICES]


def ident(track, i, shift):
    if track not in TRACKS:
        raise ValueError("Unexpected track")
    return f"{track}-{i:03d}-{shift}"


def question(track, rows, i, shift):
    if type(i) is not int or not 0 <= i < len(rows):
        raise ValueError("Unknown drawing number")
    label = ident(track, i, shift)
    inputs = rows[i]["inputs"]

    def display(v):
        return " ".join(map(str, v))

    remove = "\n".join(display(v) for v in inputs["cuts"])
    restore = "\n".join(
        f"{a} " + display(inputs["fills"][j]) for a, j in zip(LETTERS, order(shift), strict=True)
    )
    intro = (
        "Five carbon paths have been removed from a 16-tooth hydrocarbon gear. "
        "Restore exactly one path. All four options give a mass of 121998.151 Da with the driver. "
        "At 1070 pN nm each signed twist magnitude should stay between 20000 and 40000 microdegrees. "
        "The margin is the smaller distance to either limit, negative outside that range. "
        "A repair is worth its smallest estimated margin over eight signed loads. "
        "The four diameters are 0 (sectors 0 and 4), 1 (1 and 5), 2 (2 and 6), 3 (3 and 7).\n"
        "Original gear plus and minus twists in microdegrees, in diameter order\n"
        + display(inputs["twists_udeg"])
        + "\n"
        "Path columns give carbon count, angle in degrees, radius and height in tenths of an angstrom, "
        "and local strain energy change in parts per million.\n"
        "Removed paths and losses\n"
        + remove
        + "\nPossible restorations and gains\n"
        + restore
        + "\n"
    )
    if track == "repair":
        task = "Choose the repair with the highest worst margin. Return a JSON object with id and choice, a letter A to D."
    else:
        task = (
            "Choose each repair’s weakest diameter, taking the worse of its two signs. "
            "Return a JSON object with id and axes, a list of four integers 0 to 3, one for each repair A to D in order."
        )
    return dict(id=label, prompt=intro + task)


def export(track, rows):
    return {
        "questions.jsonl": transfer.lines(
            question(track, rows, i, s) for i in range(len(rows)) for s in INDICES
        )
    }


def distribution(x):
    return (
        type(x) is list
        and len(x) == 4
        and all(type(y) in (float, int) and 0 <= y <= 1 for y in x)
        and abs(math.fsum(x) - 1) <= 1e-6
    )


def valid(track, x):
    if track == "repair":
        return type(x) is str and len(x) == 1 and x in LETTERS or distribution(x)
    return (
        type(x) is list
        and len(x) == 4
        and (all(type(i) is int and i in INDICES for i in x) or all(distribution(v) for v in x))
    )


def decoded(track, raw, n):
    if type(raw) is not bytes or len(raw) > files.MAX_BYTES:
        raise ValueError("Expected at most 4 MiB")
    labels = [ident(track, i, s) for i in range(n) for s in INDICES]
    expected = set(labels)
    key = TRACKS[track]
    pending = defaultdict(list)
    issues = Counter()
    for i, line in enumerate(raw.splitlines()):
        if i >= 4096:
            raise ValueError("Too many answers")
        try:
            if len(line) > 4096:
                raise ValueError("Oversized line")
            row = parse(line.decode("utf-8"))
            if type(row) is not dict or type(row.get("id")) is not str:
                raise ValueError("Missing answer ID")
        except (ValueError, UnicodeError, RecursionError, TypeError):
            issues["unreadable"] += 1
            continue
        label = row["id"]
        if label not in expected:
            issues["unknown"] += 1
            continue
        pending[label].append(row[key] if set(row) == {"id", key} else None)
    answers = []
    for label in labels:
        v = pending[label]
        if len(v) != 1:
            issues["duplicates" if v else "missing"] += 1
        elif not valid(track, v[0]):
            issues["invalid"] += 1
        else:
            answers.append(v[0])
            continue
        answers.append(None)
    return answers, dict(issues)


def vote(x):
    if type(x) is str:
        x = LETTERS.index(x)
    if type(x) is int:
        return [float(j == x) for j in INDICES]
    return [float(v) / math.fsum(x) for v in x]


def reduce_views(track, rows, answers):
    if len(rows) * 4 != len(answers):
        raise ValueError("Missing rotation")
    result = []
    for i, row in enumerate(rows):
        chunk = answers[i * 4 : i * 4 + 4]
        if None in chunk:
            result.append(None)
            continue
        if track == "repair":
            dist = [vote(x) for x in chunk]
            scores = [
                round(math.fsum(dist[s][(j - s) % 4] for s in INDICES) / 4, 11) for j in INDICES
            ]
            result.append(min(INDICES, key=lambda j: (-scores[j], row["menu"][j])))
        else:
            axes = []
            for j in INDICES:
                dist = [vote(z[(j - s) % 4]) for s, z in enumerate(chunk)]
                axes.append(
                    max(INDICES, key=lambda a: round(math.fsum(v[a] for v in dist) / 4, 11))
                )
            result.append(axes)
    return result


def replay(track, rows, picks):
    if len(rows) != len(picks):
        raise ValueError("Missing decisions")
    out = []
    for i, (row, pick) in enumerate(zip(rows, picks, strict=True)):
        for s in INDICES:
            if track == "repair":
                if type(pick) is not int:
                    raise ValueError("Expected physical path number")
                value = LETTERS[order(s).index(row["menu"].index(pick))]
            else:
                if not valid("challenge", pick):
                    raise ValueError("Expected four axis predictions")
                value = [pick[j] for j in order(s)]
            out.append({"id": ident(track, i, s), TRACKS[track]: value})
    return transfer.lines(out)


def truth(rows, report):
    if (
        report["version"] != "paired-supports-1"
        or report["protocol"] != RULE
        or report["questions"] != PINS["support-questions"]
        or report["choices"] != PINS["support-choices"]
    ):
        raise ValueError("Different grade")
    y = []
    for row, entry in zip(rows, report["targets"], strict=True):
        m = entry["margins"]
        if (
            row["id"] != entry["id"]
            or len(m) != 4
            or any(
                len(v) != 4 or any(type(x) is not int or abs(x) > 10 * TICKS for x in v) for v in m
            )
        ):
            raise ValueError("Invalid margins")
        y.append(m)
    return y


def design_score(y, answers):
    values = [[min(v) for v in row] for row in y]
    choices = [-10 * TICKS if a is None else row[a] for a, row in zip(answers, values, strict=True)]
    alt = [-10 * TICKS if a is None else values[i ^ 1][a] for i, a in enumerate(answers)]
    optimal = [a is not None and row[a] == max(row) for a, row in zip(answers, values, strict=True)]
    count = len(choices)
    changed = both = 0
    for i in range(0, count, 2):
        a, b = answers[i : i + 2]
        changed += a is not None and b is not None and a != b
        both += optimal[i] and optimal[i + 1]
    return dict(
        mean_mdeg=sum(choices) / (count * TICKS),
        optimal=sum(optimal),
        in_band=sum(x >= 0 for x in choices),
        regret_mdeg=(sum(map(max, values)) - sum(choices)) / (count * TICKS),
        pair_changes=changed,
        swap_delta_mdeg=(sum(choices) - sum(alt)) / (count * TICKS),
        both_optimal=both,
    )


def load_score(y, answers):
    hit = extra = missed = 0
    for row, a in zip(y, answers, strict=True):
        for i, v in enumerate(row):
            low = min(v)
            if a is None:
                extra += 20 * TICKS
                missed += low < 0
            else:
                margin = v[a[i]]
                hit += margin == low
                extra += margin - low
                missed += margin >= 0 > low
    return dict(hit=hit, extra_mdeg=extra / (4 * len(y) * TICKS), missed_failure=missed)


def score(track, raw, rows, y):
    n = len(rows)
    if not n or n % 2 or len(y) != n:
        raise ValueError("Need complete pairs")
    answers, issues = decoded(track, raw, n)
    picks = reduce_views(track, rows, answers)
    stats = design_score(y, picks) if track == "repair" else load_score(y, picks)
    return dict(
        track=track, layouts=n, repairs=n * 4, invalid=picks.count(None), issues=issues, **stats
    )


def tables(rows):
    doc = read("support-choices")
    ballots = doc["decisions"]
    if (
        doc["version"] != "support-choices-1"
        or doc["job"]["protocol"] != RULE
        or doc["job"]["plan"] != PINS["support-questions"]
        or ballots["order"] != [v["id"] for v in rows]
    ):
        raise ValueError("Different ballots")
    return dict(repair=ballots["restoration"], challenge=ballots["diameter"])


def verify(rows, y, players, report):
    total = 0
    for track, ballots in players.items():
        outcomes = report["by_pair"]["all"]["repair" if track == "repair" else "direction"]
        if set(outcomes) != set(ballots) | {"uniform"}:
            raise ValueError("Different players")
        for name, picks in ballots.items():
            result = score(track, replay(track, rows, picks), rows, y)
            fields = set(result) - {"track", "layouts", "repairs", "invalid", "issues"}
            if (
                result["invalid"]
                or result["issues"]
                or any(result[k] != outcomes[name][k] for k in fields)
            ):
                raise ValueError("Replay differs for " + name)
            total += 1
    return dict(checked=total, layouts=len(rows), presentations=4 * len(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    show = sub.add_parser("show")
    packet = sub.add_parser("export")
    grade = sub.add_parser("score")
    play = sub.add_parser("replay")
    sub.add_parser("verify")
    for command in (show, packet, grade, play):
        command.add_argument("track", choices=list(TRACKS))
    show.add_argument("index", type=int)
    show.add_argument("--shift", type=int, choices=INDICES, default=0)
    packet.add_argument("folder", type=Path)
    grade.add_argument("submission", type=Path)
    play.add_argument("player")
    a = parser.parse_args(argv)
    try:
        rows = inputs()
        if a.cmd == "show":
            result = question(a.track, rows, a.index, a.shift)
        elif a.cmd == "export":
            result = files.write_new(a.folder, export(a.track, rows))
        else:
            report = read("paired-supports")
            y = truth(rows, report)
            if a.cmd == "verify":
                result = verify(rows, y, tables(rows), report)
            else:
                if a.cmd == "replay":
                    table = tables(rows)[a.track]
                    if a.player not in table:
                        raise ValueError("Unknown player")
                    payload = replay(a.track, rows, table[a.player])
                else:
                    payload = files.response(a.submission)
                result = score(a.track, payload, rows, y)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
