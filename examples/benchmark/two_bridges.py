"""Play the Two Bridges sample with Python's standard library and AtomBench.

Export the questions only. Keep the two roles separate and send one prompt at
a time. A grader in possession of the reports can inspect all the answers.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
from itertools import combinations
from pathlib import Path

from atombench import files, transfer
from atompile.practice import parse

ROOT = Path(__file__).resolve().parents[2] / "reports"
RULE = "0739acef3f4c49894d9f046bfada2b78698a5bb709a8a7b97a348088466ab973"
SCHEME = "52487a5e0acfa4296f8029affe2bd96bcd06d1b725c10914d207cd0867f8d410"
PINS = {
    "bridge-interactions.json": "5d6a65f2fbe215bd47f76ba10779014df6d5ae86cb07f7422eea826276a3518a",
    "bridge-choices.json": "3c2ccc051acf8475b3af12e373f889be4c85c92d7d208aecde13e003c4d284e2",
    "bridge-rankings.json.gz": "ae9625cfbfcd0028b55352c6a3ac0c53e1480f8b58b5950aa9a684a888ef9eee",
    "bridge-screen.json": "99c9c8771f7ae69d8c6fd4d6f14d62b1f1dab13fd61fc1febe7c684a985ee630",
    "bridge-sample.json.gz": "8abfb2bbd09b3ab695eb39ad5e8b21024f167236cb6af9a11c70892cd3188c81",
}
MAX = 24_000_000
MASSES = {16: 122094239, 20: 122046195, 24: 121998151}
AXES = ("04", "15", "26", "37")
TICKS = 100_000_000
TRACKS = {"design": 4, "challenge": 1}
LETTERS = range(4)


def read(name):
    if name not in PINS:
        raise ValueError("This receipt is not available yet")
    path = ROOT / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX:
        raise ValueError("Missing or oversized benchmark data")
    with path.open("rb") as stream:
        raw = stream.read(MAX + 1)
    if len(raw) > MAX or files.digest(raw) != PINS[name]:
        raise ValueError("Wrong receipt " + name)
    if name.endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            raw = stream.read(MAX + 1)
        if len(raw) > MAX:
            raise ValueError("Large benchmark data")
    return parse(raw)


def wheel(f, terms, paths):
    ix = tuple(paths[:6]) + tuple(x + 20 for x in paths[6:])
    if (
        len(ix) != 8
        or any(type(z) is not int for z in ix)
        or tuple(sorted(set(ix))) != ix
        or not 0 <= ix[5] < 20 <= ix[6] <= ix[7] < 97
        or ix[0] < 0
    ):
        raise ValueError("Invalid drawing")
    rows = []
    for j in ix:
        kind, sites, angle, radius, height, energy = f["chains"][j]
        rows.append([kind * len(sites), angle, radius, height, kind * energy])
    v = [sum(terms[(j,)][a] for j in ix) for a in LETTERS]
    w = [x + sum(terms[pair][a] for pair in combinations(ix, 2)) for a, x in enumerate(v)]

    def margins(values):
        result = []
        for axis, r in zip(AXES, values, strict=True):
            ratio = max(0.25, min(4.0, 1.0 + r / TICKS))
            a, b = (f["angles_mdeg"][axis + sign] * ratio for sign in "+-")
            result.append(round(TICKS * min(min(a, b) - 20, 40 - max(a, b))))
        return result

    return dict(rows=rows, single=margins(v), pair=margins(w))


def panel(base, ballot, claims):
    if (
        base["protocol"] != SCHEME
        or ballot["protocol"] != RULE
        or ballot["sample"] != 1024
        or ballot["axes"] != list(AXES)
        or len(base["inputs"]) != 4709
    ):
        raise ValueError("Wrong bridge protocol")
    terms = {tuple(z["ids"]): v for z, v in zip(base["inputs"], base["terms"], strict=True)}
    methods = ballot["methods"]
    attacks = ballot["challengers"]
    if len(terms) != 4709 or len(set(methods)) != 17 or attacks != methods[1:]:
        raise ValueError("Different policies or interactions")
    examples = []
    f = base["features"]
    for level in MASSES:
        block = claims["by_carbon"][str(level)]
        ids = block["choices"]["sample"]["accepted"]
        if len(ids) != 1024 or len(set(ids)) != 1024:
            raise ValueError("Expected distinct programs")
        for j in ids:
            k = str(j)
            row = block["forecasts"][k]
            geometry = block["geometry"][k]
            z = wheel(f, terms, row["paths"])
            d = dict(zip(methods, row["scores"], strict=True))
            c = dict(zip(attacks, row["axes"], strict=True))
            if (
                geometry["status"] != "eligible"
                or sum(r[0] for r in z["rows"]) != -level
                or d["gain"] != sum(r[-1] for r in z["rows"])
                or any(
                    d[name] != min(z[name]) or c[name] != z[name].index(min(z[name]))
                    for name in ("single", "pair")
                )
            ):
                raise ValueError("Unable to reproduce controls")
            examples.append(
                dict(
                    level=level,
                    index=j,
                    carbon=geometry["carbon_sha256"],
                    wheel=z,
                    design=d,
                    challenge=c,
                )
            )
    return examples


def inputs():
    b = read("bridge-interactions.json")
    doc = read("bridge-choices.json")
    claims = read("bridge-rankings.json.gz")
    if doc["archive"] != PINS["bridge-rankings.json.gz"]:
        raise ValueError("Wrong archive")
    return panel(b, doc, claims)


def shown(row):
    v = row["wheel"]

    def line(seq):
        return " ".join(map(str, seq))

    return (
        "\n".join(line(site) for site in v["rows"])
        + "\nSingle "
        + line(v["single"])
        + "\nPair "
        + line(v["pair"])
    )


def items(track, rows):
    n = TRACKS[track]
    if not rows or len(rows) % 4:
        raise ValueError("Use complete groups")
    return [rows[i : i + n] for i in range(0, len(rows), n)]


def labels(track, rows):
    return [{"id": f"bridges-{track}-{i:04d}"} for i in range(len(rows) // TRACKS[track])]


def question(track, rows, i):
    n = TRACKS[track]
    bunch = rows[i * n : (i + 1) * n]
    if (
        type(i) is not int
        or not 0 <= i < len(rows) // n
        or len(bunch) != n
        or len({r["level"] for r in bunch}) != 1
    ):
        raise ValueError("Unknown question or mixed masses")
    mass = MASSES[bunch[0]["level"]]
    intro = (
        "A 16-tooth carbon gear loses six chains and regains two. Each listed drawing with its driver "
        f"weighs {mass // 1000}.{mass % 1000:03d} Da. The teeth and hub are fixed. "
        "A spring network estimates the twist at 1070 pN nm. Each sign of each load should give "
        "20 to 40 millidegrees. A margin is the distance to the nearer limit, negative outside the band. "
        "Use the lower margin of the two signs on each diameter. Each gear is scored by its lowest margin.\n"
        "Each row gives signed carbon count, angle in degrees, radius and height in tenths of an angstrom "
        "and signed strain energy change in ppm. Negative counts indicate cuts. "
        "Single predicts margins by adding isolated changes. Pair also includes all two-edit interactions. "
        "Both are approximations in units of 0.00000001 millidegrees, in order of diameters "
        "0 (sectors 0 and 4), 1 (1 and 5), 2 (2 and 6), 3 (3 and 7).\n"
    )
    if track == "design":
        body = "\n".join(f"Option {j}\n" + shown(drawing) for j, drawing in enumerate(bunch))
        request = "Choose the option with the highest worst margin when solved as a whole."
    else:
        body = shown(bunch[0])
        request = "Choose the weakest diameter of this wheel when solved as a whole."
    return dict(
        id=f"bridges-{track}-{i:04d}",
        prompt=intro
        + body
        + "\n"
        + request
        + " Return the question id and an integer move from 0 to 3 as one JSON object.",
    )


def export(track, rows):
    groups = items(track, rows)
    return {"questions.jsonl": transfer.lines(question(track, rows, i) for i in range(len(groups)))}


def replay(track, rows, method):
    if track == "design":
        values = [
            min(LETTERS, key=lambda i: (-group[i]["design"][method], group[i]["index"]))
            for group in items(track, rows)
        ]
    else:
        values = [r["challenge"][method] for r in rows]
    return transfer.submit(labels(track, rows), values, 4)


def truth(rows):
    doc = read("bridge-screen.json")
    raw = read("bridge-sample.json.gz")
    by_name = {v["name"]: v for v in raw}
    if (
        doc["protocol"] != RULE
        or doc["picks"] != PINS["bridge-choices.json"]
        or doc["archive"] != PINS["bridge-sample.json.gz"]
        or len(by_name) != len(raw)
    ):
        raise ValueError("Wrong outcome archive")
    y = []
    for z in rows:
        result = by_name[f"b{z['level']}-{z['index']:07d}"]
        margins = result["axes"]
        if (
            result["carbon_sha256"] != z["carbon"]
            or len(margins) != 4
            or any(type(m) is not int or abs(m) > 10 * TICKS for m in margins)
            or (result["k_A2"] is None and margins != [-10 * TICKS] * 4)
        ):
            raise ValueError("Unknown result")
        y.append((margins, result["k_A2"] is not None))
    return doc, y


def design(answers, groups):
    wins = inside = total = regret = missing = 0
    for choice, group in zip(answers, groups, strict=True):
        margins = [min(row[0]) for row in group]
        best = max(margins)
        actual = -10 * TICKS if choice is None else margins[choice]
        total += actual
        regret += best - actual
        wins += choice is not None and actual == best
        inside += actual >= 0
        missing += choice is not None and not group[choice][1]
    scale = len(groups) * TICKS
    return dict(
        mean_mdeg=total / scale,
        regret_mdeg=regret / scale,
        optimal=wins,
        in_band=inside,
        unresolved=missing,
    )


def challenge(answers, groups):
    hits = missed = gap = resolved = 0
    for choice, ((margin, ok),) in zip(answers, groups, strict=True):
        low = min(margin)
        if choice is None:
            gap += 20 * TICKS
            missed += low < 0
        else:
            gap += margin[choice] - low
            hits += margin[choice] == low
            resolved += ok and margin[choice] == low
            missed += margin[choice] >= 0 > low
    return dict(
        hit=hits,
        hit_resolved=resolved,
        missed_failure=missed,
        extra_mdeg=gap / (len(groups) * TICKS),
    )


def score(track, raw, rows, y):
    if len(rows) != len(y) or not rows or len(rows) % 4:
        raise ValueError("Incomplete answer key")
    decoded, issues = transfer.decode(raw, labels(track, rows), 4)
    groups = items(track, y)
    levels = [z[0]["level"] for z in items(track, rows)]

    def part(ix):
        responses = [decoded[j] for j in ix]
        outcomes = [groups[j] for j in ix]
        points = (design if track == "design" else challenge)(responses, outcomes)
        return dict(questions=len(ix), invalid=responses.count(None), **points)

    parts = {
        str(k): part([i for i, lvl in enumerate(levels) if lvl == k]) for k in sorted(set(levels))
    }
    return dict(track=track, issues=issues, by_carbon=parts, total=part(range(len(decoded))))


def verify(rows, doc, y):
    checks = 0
    for track, key in [("design", "designers"), ("challenge", "challengers")]:
        for player in rows[0][track]:
            result = score(track, replay(track, rows, player), rows, y)
            if result["issues"] or result["total"]["invalid"]:
                raise ValueError("Unexpected invalid answer")
            for level in MASSES:
                target = doc["by_carbon"][str(level)]["selection"][key][player]
                for field, value in result["by_carbon"][str(level)].items():
                    if field not in ("questions", "invalid") and target[field] != value:
                        raise ValueError("Different score for " + player + " " + field)
                checks += 1
    return dict(checked=checks, drawings=len(rows), groups=len(rows) // 4)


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
            doc, y = truth(rows)
            if a.cmd == "verify":
                result = verify(rows, doc, y)
            else:
                if a.cmd == "replay":
                    if a.player not in rows[0][a.track]:
                        raise ValueError(
                            "Unknown player, available choices include "
                            + ", ".join(sorted(rows[0][a.track]))
                        )
                    payload = replay(a.track, rows, a.player)
                else:
                    payload = files.response(a.submission)
                result = score(a.track, payload, rows, y)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
