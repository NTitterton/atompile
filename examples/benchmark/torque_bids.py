"""Play Torque Bids with the existing AtomBench wheel or zipapp and Python 3.11+.

Give a competitor only the exported packet. Use the same packet for competitors
in one track. The direct track shows seven levels together. In the forecast
track, present each question separately.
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
PINS = {
    "torque-bids-questions": "243f7c3841a67a26a23a559be0e7aac1e06ac22ce18ffb84d3f9c332ed4158e1",
    "torque-bids-choices": "e50f1c3d33afae4153f7076b6595f477874aafcf5436df0f859e5aacf91407c4",
    "tested-torque": "33c4618c1abaad7fce987817dd67cc88917a417db9179cc333b4f631097c2db4",
    "torque-bids": "a423bcd038366a6f878c7ea8e786acfd508770855c8fb10b2084009bd985d251",
}
RULE = "9872a7f96e86b9792df721c9780aee0032a00706e4e1ee9e8462ee43197ca6a1"
SCHEDULE = "49fc9ec3d8615a930b2908398fffcbbf381d4fc90e248d68aecd0542348160a8"
ARMS = ("loss", "original", "shared", "spring")
GRID = (1000, 1040, 1045, 1050, 1055, 1060, 1065)
LABELS = ("04+", "04-", "15+", "15-", "26+", "26-", "37+", "37-")
TRACKS = {"direct": "torque_pN_nm", "forecast": "probabilities"}
LIMIT = 4_000_000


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
    q = read("torque-bids-questions")
    cases = q["cases"]
    if (
        q["version"] != "torque-bids-questions-1"
        or q["protocol"] != RULE
        or q["labels"] != list(LABELS)
        or len(cases) != 28
    ):
        raise ValueError("Different question panel")
    out = []
    for j, row in enumerate(cases):
        v = row["inputs"]
        angles = v["estimate_udeg"]
        if (
            set(row) != {"inputs", "name", "arm"}
            or row["arm"] != ARMS[j % 4]
            or set(v) != {"mass_mDa", "nominal_pN_nm", "estimate_udeg"}
            or v["mass_mDa"] != 121998151
            or v["nominal_pN_nm"] != GRID[j // 4]
            or len(angles) != 8
            or any(type(a) is not int or not 1000 <= a < 100000 for a in angles)
        ):
            raise ValueError("Different inputs")
        out.append(angles)
    return out


def ids(track):
    if track not in TRACKS:
        raise ValueError("Unknown game")
    return [f"{track}-{i:02d}" for i in range(4 if track == "direct" else 28)]


def question(track, rows, i):
    labels = ids(track)
    if type(i) is not int or not 0 <= i < len(labels):
        raise ValueError("Question index out of range")
    intro = (
        "A pair of carbon gears weighs 121998151 mDa. Fix the hub. For each signed "
        "tooth pair apply 535 pN nm, increase to the stated magnitude in that direction "
        "and release. The gear must settle without damage, twist 20000 to 40000 "
        "millionths of a degree inclusive at the final load, and return to its starting "
        "shape on release. Each test starts from the original rest state.\n"
        "The first number on each line is torque in pN nm, followed by eight spring "
        "estimates in millionths of a degree in this order\n" + " ".join(LABELS) + "\n"
    )
    if track == "direct":
        indices = range(i, 28, 4)
        request = (
            "Bid one listed torque. Earn that torque if all eight tests pass there, "
            "otherwise earn zero. You can abstain with 0. Maximize credited torque. "
            "Return a JSON object with id and the integer torque_pN_nm."
        )
    else:
        indices = (i,)
        request = (
            "Estimate the pass probability of each test. Return a JSON object with "
            "id and probabilities, an array of eight values from 0 to 1 in the stated order."
        )
    estimates = "\n".join(f"{GRID[j // 4]} " + " ".join(map(str, rows[j])) for j in indices)
    return dict(id=labels[i], prompt=intro + estimates + "\n" + request)


def export(track, rows):
    return {
        "questions.jsonl": transfer.lines(question(track, rows, i) for i in range(len(ids(track))))
    }


def valid(track, x):
    if track == "direct":
        return type(x) is int and x in (0, *GRID)
    return (
        type(x) is list
        and len(x) == 8
        and all(type(y) in (float, int) and 0 <= y <= 1 and math.isfinite(y) for y in x)
    )


def decoded(track, raw):
    if type(raw) is not bytes or len(raw) > files.MAX_BYTES:
        raise ValueError("Expected at most 4 MiB")
    labels = ids(track)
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
        if label not in labels:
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


def offers(track, answers):
    if len(answers) != len(ids(track)):
        raise ValueError("Different answer count")
    if track == "direct":
        return answers
    result = []
    for i in range(4):
        forecasts = answers[i::4]
        if None in forecasts:
            result.append(None)
        else:
            result.append(
                max(
                    (
                        level
                        for level, v in zip(GRID, forecasts, strict=True)
                        if min(round(float(z), 11) for z in v) >= 0.5
                    ),
                    default=0,
                )
            )
    return result


def truth(doc):
    if doc["protocol"] != SCHEDULE or doc["attempts"] != 320 or doc["baseline_checks"] != 24:
        raise ValueError("Missing trial")
    y = []
    for level in GRID:
        for arm in ARMS:
            panel = doc["directions"][f"{arm}-{level}"]
            if set(panel) != set(LABELS):
                raise ValueError("Missing signed test")
            line = []
            for tag in LABELS:
                v = panel[tag]
                ok = (
                    v["status"] == "resolved"
                    and v["returns"] is True
                    and 20 <= v["along_mdeg"] <= 40
                )
                if v["passed"] is not ok:
                    raise ValueError("Inconsistent twist or recovery")
                line.append(int(ok))
            y.append(line)
    return y


def score(track, raw, y):
    if len(y) != 28 or any(
        len(v) != 8 or any(type(k) is not int or k not in (0, 1) for k in v) for v in y
    ):
        raise ValueError("Expected 224 outcomes")
    answers, issues = decoded(track, raw)
    bids = offers(track, answers)
    eligible = [[q for q, row in zip(GRID, y[i::4], strict=True) if all(row)] for i in range(4)]
    best = [max(levels, default=0) for levels in eligible]
    paid = [b if b in levels else 0 for b, levels in zip(bids, eligible, strict=True)]
    result = dict(
        credited=dict(zip(ARMS, paid, strict=True)),
        mean_pN_nm=sum(paid) / 4,
        failed=sum(b not in (None, 0) and not v for b, v in zip(bids, paid, strict=True)),
        abstained=bids.count(0),
        best=sum(a == b for a, b in zip(bids, best, strict=True)),
        regret_pN_nm=sum(best) - sum(paid),
    )
    out = dict(
        track=track,
        issues=issues,
        invalid=bids.count(None),
        bids=dict(zip(ARMS, bids, strict=True)),
        result=result,
    )
    if track == "forecast":
        errors = [
            8.0
            if a is None
            else math.fsum((round(float(p), 11) - t) ** 2 for p, t in zip(a, v, strict=True))
            for a, v in zip(answers, y, strict=True)
        ]
        out["brier"] = math.fsum(errors) / 224
    return out


def replay(track, values):
    seq = [values[a] for a in ARMS] if track == "direct" else values
    return transfer.lines({"id": k, TRACKS[track]: v} for k, v in zip(ids(track), seq, strict=True))


def tables():
    data = read("torque-bids-choices")
    if data["protocol"] != RULE or data["board"] != PINS["torque-bids-questions"]:
        raise ValueError("Different prediction record")
    d = data["decisions"]
    return {"direct": d["bids"], "forecast": d["probabilities"]}


def verify(y, players, doc):
    if (
        doc["protocol"] != RULE
        or doc["choices"] != PINS["torque-bids-choices"]
        or doc["measurements"] != PINS["tested-torque"]
        or doc["board"] != PINS["torque-bids-questions"]
        or set(players["direct"]) != set(doc["results"])
        or len(players["direct"]) != 26
        or set(players["forecast"]) != set(doc["brier"])
        or len(players["forecast"]) != 18
    ):
        raise ValueError("Unexpected competitors")
    totals = {}
    for track, table in players.items():
        totals[track] = {}
        for name, v in table.items():
            row = score(track, replay(track, v), y)
            if (
                row["invalid"]
                or row["issues"]
                or row["bids"] != players["direct"][name]
                or row["result"] != doc["results"][name]
                or track == "forecast"
                and abs(row["brier"] - doc["brier"][name]) > 1e-11
            ):
                raise ValueError("Unreproduced bids for " + name)
            totals[track][name] = row["result"]["mean_pN_nm"]
    return dict(checked=sum(map(len, totals.values())), mean_pN_nm=totals)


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
    packet.add_argument("folder", type=Path)
    grade.add_argument("submission", type=Path)
    play.add_argument("player")
    a = parser.parse_args(argv)
    try:
        rows = inputs()
        if a.cmd == "show":
            result = question(a.track, rows, a.index)
        elif a.cmd == "export":
            result = files.write_new(a.folder, export(a.track, rows))
        else:
            y = truth(read("tested-torque"))
            if a.cmd == "verify":
                result = verify(y, tables(), read("torque-bids"))
            else:
                if a.cmd == "replay":
                    table = tables()[a.track]
                    if a.player not in table:
                        raise ValueError("Unknown player")
                    payload = replay(a.track, table[a.player])
                else:
                    payload = files.response(a.submission)
                result = score(a.track, payload, y)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
