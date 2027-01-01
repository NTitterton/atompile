"""Eight Signs, a probability and inspection task for the released AtomBench tools.

Use Python 3.11 or later with PYTHONPATH=src. Give competitors the exported
questions and practice examples only. No model, simulator or network is needed.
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
    "sign-examples": "705a140eecdd44e1d5dad58e95ebebbbfa6808b1f6e25165f0d86865f2a8fa33",
    "sign-predictions": "c926c6e1cfcf9a0754d6760310472eb1bcee1f7c38a9077e706b009d42f50c92",
    "all-cuts": "59e88c6360b86823d1dd6e85469ad1f6e3185f42576174484c4f19f9cdb12a41",
    "eight-signs": "83b23ee69e3cebdd1791635a870d5de5de59176d0aafc6b3fd464bb3310002b2",
}
RULE = "c4ac78e2e6f4171b8dcc1005a708bdc19f505bee29eadb7e368ffb3ed526781d"
N = 196
TRAIN = 88
WIDTH = 8
LABELS = ("04+", "04-", "15+", "15-", "26+", "26-", "37+", "37-")
GROUPS = {"one": 5, "two": 35, "three": 77, "four": 79}
SHIFTS = (0, 2, 4, 6)
FIELD = {"forecaster": "probabilities", "inspector": "weights"}
LIMIT = 32_000_000
EPS = 1e-9


def read(name):
    if name not in PINS:
        raise ValueError("The results for this exercise have not been published yet")
    path = ROOT / (name + ".json")
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Missing or oversized benchmark file")
    with path.open("rb") as file:
        raw = file.read(LIMIT + 1)
    if len(raw) > LIMIT or files.digest(raw) != PINS[name]:
        raise ValueError("Different " + name + " record")
    return parse(raw)


def valid_signs(values):
    return (
        type(values) is list
        and len(values) == WIDTH
        and all(type(t) is int and t in (0, 1) for t in values)
    )


def inputs():
    doc = read("sign-examples")
    train, cases = doc["training"], doc["evaluation"]
    if (
        doc["version"] != "sign-archive-1"
        or doc["protocol"] != RULE
        or doc["labels"] != list(LABELS)
        or len(train) != TRAIN
        or len(cases) != N
        or any(not valid_signs(x["targets"]) for x in train)
        or any(set(c) != {"name", "inputs", "group", "carbon_sha256"} for c in cases)
        or Counter(c["group"] for c in cases) != GROUPS
        or len({c["carbon_sha256"] for c in cases}) != N
        or [c["name"] for c in cases] != sorted({c["name"] for c in cases})
    ):
        raise ValueError("Different forecasting set")
    for c in train + cases:
        payload = c["inputs"]
        v = payload["estimate_udeg"]
        if (
            set(payload) != {"mass_mDa", "nominal_pN_nm", "estimate_udeg"}
            or len(v) != WIDTH
            or any(type(k) is not int or not 1000 <= k < 100000 for k in v)
            or type(payload["mass_mDa"]) is not int
            or not 100000000 <= payload["mass_mDa"] < 150000000
            or type(payload["nominal_pN_nm"]) is not int
            or payload["nominal_pN_nm"] not in (875, 1070, 1265)
        ):
            raise ValueError("Different initial estimates")
    if any(row["inputs"]["nominal_pN_nm"] != 1070 for row in cases):
        raise ValueError("Different test torque")
    return train, cases


def ident(role, i, shift):
    return f"sign-{role}-{i:03d}-{shift}"


def order(shift):
    if type(shift) is not int or shift not in SHIFTS:
        raise ValueError("Unknown presentation")
    return tuple((j + shift) % WIDTH for j in range(WIDTH))


def question(role, x, i, shift):
    points = "\n".join(f"{LABELS[j]} {x['estimate_udeg'][j]:05d}" for j in order(shift))
    intro = (
        f"H16 gear. Pair mass {x['mass_mDa']:09d} mDa. Torque {x['nominal_pN_nm']:04d} pN nm. Separate static tests.\n"
        "Each signed load must settle without damage, twist 20000 through 40000 millionths of a degree in that direction and recover on release.\n"
        f"Spring estimates in millionths of a degree by signed tooth pair\n{points}\n"
    )
    prompt = {
        "forecaster": "Estimate the probability that each test passes. Give eight probabilities between 0 and 1 in the order shown.",
        "inspector": "A forecaster sees the same inputs. Which test will have the largest squared probability error? Assign eight nonnegative inspection weights in the order shown. They must sum to one.",
    }
    return dict(id=ident(role, i, shift), prompt=intro + prompt[role])


def export(role, train, cases):
    rows = (question(role, c["inputs"], i, s) for i, c in enumerate(cases) for s in SHIFTS)
    examples = []
    for i, c in enumerate(train):
        prompt = question(role, c["inputs"], i, 0)["prompt"]
        examples.append(dict(prompt=prompt, passes=c["targets"]))
    return {"questions.jsonl": transfer.lines(rows), "practice.jsonl": transfer.lines(examples)}


def valid(role, x):
    return (
        type(x) is list
        and len(x) == WIDTH
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in x)
        and (role == "forecaster" or abs(math.fsum(x) - 1.0) <= EPS)
    )


def decoded(role, raw, n):
    if type(raw) is not bytes or len(raw) > files.MAX_BYTES or not 0 < n <= N:
        raise ValueError("Expected a response of at most 4 MiB")
    key = FIELD[role]
    expected = {ident(role, i, s) for i in range(n) for s in SHIFTS}
    pending = defaultdict(list)
    errors = Counter()
    for line_no, line in enumerate(raw.splitlines()):
        if line_no >= 4096:
            raise ValueError("Too many answers")
        try:
            if len(line) > 4096:
                raise ValueError("Oversized answer")
            entry = parse(line)
            if type(entry) is not dict or type(entry.get("id")) is not str:
                raise ValueError("Missing id")
        except (ValueError, UnicodeError, TypeError, RecursionError):
            errors["unreadable_lines"] += 1
            continue
        identity = entry["id"]
        if identity not in expected:
            errors["unknown"] += 1
            continue
        pending[identity].append(entry[key] if set(entry) == {"id", key} else None)
    out = []
    for i in range(n):
        views = []
        for s in SHIFTS:
            proposals = pending[ident(role, i, s)]
            if not proposals:
                errors["missing"] += 1
            elif len(proposals) > 1:
                errors["duplicates"] += 1
            elif not valid(role, proposals[0]):
                errors["invalid"] += 1
            else:
                canonical = [0.0] * WIDTH
                for j, x in zip(order(s), proposals[0], strict=True):
                    canonical[j] = x if role == "forecaster" else x / math.fsum(proposals[0])
                views.append(canonical)
        if len(views) != len(SHIFTS):
            out.append(None)
        else:
            out.append([math.fsum(column) / len(views) for column in zip(*views, strict=True)])
    return out, dict(errors)


def mean(values):
    return math.fsum(values) / len(values)


def score(role, raw, targets, opponent=None):
    if not targets or not all(map(valid_signs, targets)):
        raise ValueError("Need all eight labels on every wheel")
    result, issues = decoded(role, raw, len(targets))
    invalid = result.count(None)
    common = dict(
        role=role, wheels=len(targets), signs=len(targets) * WIDTH, invalid=invalid, issues=issues
    )
    if role == "forecaster":
        if opponent is not None:
            raise ValueError("A forecaster has no opponent input")
        squares = []
        mistakes = 0
        for forecast, y in zip(result, targets, strict=True):
            if forecast is None:
                squares.append([1.0] * WIDTH)
                mistakes += WIDTH
            else:
                pairs = list(zip(forecast, y, strict=True))
                squares.append([(p - t) ** 2 for p, t in pairs])
                mistakes += sum((p >= 0.5) != t for p, t in pairs)
        return dict(
            **common,
            brier=mean([mean(v) for v in squares]),
            class_errors=mistakes,
            sign_brier={
                k: mean(col) for k, col in zip(LABELS, zip(*squares, strict=True), strict=True)
            },
        )
    if (
        opponent is None
        or len(opponent) != len(targets)
        or not all(valid("forecaster", v) for v in opponent)
    ):
        raise ValueError("The inspector requires a frozen opponent")
    focused = []
    uniform = []
    chosen = []
    for weights, forecast, y in zip(result, opponent, targets, strict=True):
        loss = [(p - t) ** 2 for p, t in zip(forecast, y, strict=True)]
        uniform.append(mean(loss))
        if weights is None:
            focused.append(0.0)
            chosen.append(0.0)
            continue
        focused.append(math.fsum(p * v for p, v in zip(weights, loss, strict=True)))
        chosen.append(loss[weights.index(max(weights))])
    return dict(
        **common,
        uniform=mean(uniform),
        focused=mean(focused),
        largest_weight=mean(chosen),
        mixture=(mean(uniform) + mean(focused)) / 2,
    )


def replay(role, values):
    """Expand an already averaged, canonical forecast into its four equivalent views."""
    if not values or any(not valid(role, x) for x in values):
        raise ValueError("Missing or invalid answer vectors")
    return transfer.lines(
        {"id": ident(role, i, s), FIELD[role]: [x[j] for j in order(s)]}
        for i, x in enumerate(values)
        for s in SHIFTS
    )


def outcomes(cases, forces):
    if (
        forces["new"] != [row["name"] for row in cases]
        or set(forces["new"]) & set(forces["reused"])
        or forces["states"] != forces["repeated"]
    ):
        raise ValueError("Different measurement panel")
    answers = []
    for case in cases:
        record = forces["results"][case["name"]]
        x = case["inputs"]
        axis = record["directions"]
        if (
            set(axis) != set(LABELS)
            or x["mass_mDa"] != record["mass_mDa"]
            or record["nominal_pN_nm"] != 1070
        ):
            raise ValueError("Different load panel")
        y = []
        for label, estimate in zip(LABELS, x["estimate_udeg"], strict=True):
            r = axis[label]
            angle = r["along_mdeg"]
            if (
                r["load"] != (1070 if label[-1] == "+" else -1070)
                or round(r["estimate_mdeg"] * 1000) != estimate
                or any(type(r[k]) is not bool for k in ("valid", "returns", "passed"))
                or r["status"] not in ("resolved", "stopped", "unresolved", "damaged")
                or r["valid"]
                and (
                    r["status"] != "resolved"
                    or type(angle) not in (int, float)
                    or not math.isfinite(angle)
                )
            ):
                raise ValueError("Wrong sign, starting estimate or force status")
            ok = r["valid"] and r["returns"] and 20 <= angle <= 40
            if ok != r["passed"]:
                raise ValueError("Incorrect sign grade")
            y.append(int(ok))
        if sum(y) != record["successes"] or all(y) != record["passed"]:
            raise ValueError("Incorrect wheel grade")
        answers.append(y)
    return answers


def answers(cases):
    choices = read("sign-predictions")
    forces = read("all-cuts")
    report = read("eight-signs")
    names = [row["name"] for row in cases]
    record = choices["decisions"]
    grades = report["decision"]
    if (
        choices["job"]["protocol"] != RULE
        or choices["job"]["plan"] != PINS["sign-examples"]
        or report["protocol"] != RULE
        or report["inputs"] != PINS["sign-examples"]
        or report["predictions"] != PINS["sign-predictions"]
        or report["forces"] != PINS["all-cuts"]
        or record["names"] != names
        or record["signs"] != list(LABELS)
        or grades["names"] != names
    ):
        raise ValueError("Mismatched prediction or grading release")
    y = outcomes(cases, forces)
    if grades["observed"] != y:
        raise ValueError("Outcomes disagree with the observed signed tests")
    return y, {"forecaster": record["probabilities"], "inspector": record["inspection"]}, grades


def verify(y, policies, record):
    opponent = policies["forecaster"]["league"]
    checked = {}
    for role, table in policies.items():
        forecast = role == "forecaster"
        rows = record["players"] if forecast else record["inspectors"]["players"]
        if set(rows) != set(table) or len(rows) != (17 if forecast else 12):
            raise ValueError("Different competitor set")
        checked[role] = {}
        for name, values in table.items():
            if len(values) != len(y):
                raise ValueError("Wrong predictions panel")
            result = score(role, replay(role, values), y, None if forecast else opponent)
            if result["invalid"] or result["issues"]:
                raise ValueError("Incomplete archived player")
            expected = rows[name]
            if forecast:
                error = abs(result["brier"] - expected["brier"])
                per = [
                    abs(result["sign_brier"][label] - expected["signs"][label]["brier"])
                    for label in LABELS
                ]
                if max([error, *per]) > EPS:
                    raise ValueError("Unreproduced forecast")
                checked[role][name] = result["brier"]
            else:
                if abs(result["uniform"] - record["inspectors"]["uniform"]) > EPS or any(
                    abs(result[k] - expected[k]) > EPS for k in ("focused", "mixture")
                ):
                    raise ValueError("Unreproduced inspection")
                checked[role][name] = result["focused"]
    return dict(checked=sum(map(len, checked.values())), scores=checked)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_subparsers(dest="command", required=True)
    show = op.add_parser("show")
    publish = op.add_parser("export")
    grade = op.add_parser("score")
    play = op.add_parser("replay")
    op.add_parser("verify")
    for command in (show, publish, grade, play):
        command.add_argument("role", choices=list(FIELD))
    show.add_argument("index", type=int)
    show.add_argument("--shift", type=int, choices=SHIFTS, default=0)
    publish.add_argument("folder", type=Path)
    grade.add_argument("submission", type=Path)
    play.add_argument("player")
    args = parser.parse_args(argv)
    try:
        train, cases = inputs()
        if args.command == "show":
            if not 0 <= args.index < N:
                raise ValueError("Use a wheel number from 0 to 195")
            result = question(args.role, cases[args.index]["inputs"], args.index, args.shift)
        elif args.command == "export":
            result = files.write_new(args.folder, export(args.role, train, cases))
        else:
            y, policies, record = answers(cases)
            if args.command == "verify":
                result = verify(y, policies, record)
            else:
                if args.command == "replay":
                    if args.player not in policies[args.role]:
                        raise ValueError("Unknown " + args.role)
                    raw = replay(args.role, policies[args.role][args.player])
                else:
                    raw = files.response(args.submission)
                opponent = policies["forecaster"]["league"] if args.role == "inspector" else None
                result = score(args.role, raw, y, opponent)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
