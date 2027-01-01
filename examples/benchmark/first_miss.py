"""First Miss. Choose an order of eight directional tests per gear.
The 1.0 AtomBench packages or this checkout provide the portable file helpers.
No model checkpoint, simulator, NumPy or GPU is required.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from atombench import files, transfer
from atompile.practice import parse

ROOT = Path(__file__).resolve().parents[2] / "reports"
PINS = {
    "sign-examples": "705a140eecdd44e1d5dad58e95ebebbbfa6808b1f6e25165f0d86865f2a8fa33",
    "miss-orders": "986c9edf2277e6564e143c49fddad9ea7d957b3e645237e55952a703ed91b594",
    "all-cuts": "59e88c6360b86823d1dd6e85469ad1f6e3185f42576174484c4f19f9cdb12a41",
    "first-miss": "51348ad212aeaec2be88577250c8725d4df6db7ae7c23e654d62bba2f1780b7f",
}
SCHEDULE = "26c8012d55879a0c05a834ef4599bd62e7b464191a97874755f6a1d954ea3496"
RULE = "c4ac78e2e6f4171b8dcc1005a708bdc19f505bee29eadb7e368ffb3ed526781d"
N = 196
TRAIN = 88
WIDTH = 8
LABELS = ("04+", "04-", "15+", "15-", "26+", "26-", "37+", "37-")
GROUPS = {"one": 5, "two": 35, "three": 77, "four": 79}
LIMIT = 32_000_000
INDICES = tuple(range(8))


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


def ident(i):
    return f"miss-{i:03d}"


def prompt(x):
    pairs = "\n".join(
        f"{i} {key} {value}"
        for i, (key, value) in enumerate(zip(LABELS, x["estimate_udeg"], strict=True))
    )
    return (
        f"Gear pair mass {x['mass_mDa']} millidaltons. Torque {x['nominal_pN_nm']} pN nm.\n"
        "Each sign starts independently. It passes if the gear settles without damage, "
        "twists 20000 to 40000 millionths of a degree inclusive in that direction and "
        "recovers on release. An invalid attempt counts as a miss. "
        "Stop at the first miss or after eight attempts. Minimize attempts.\n"
        "Give a test order with each integer 0 through 7 exactly once. "
        "Columns are index, signed load, spring estimate in millionths of a degree.\n" + pairs
    )


def export(train, cases):
    return {
        "questions.jsonl": transfer.lines(
            dict(id=ident(i), prompt=prompt(r["inputs"])) for i, r in enumerate(cases)
        ),
        "practice.jsonl": transfer.lines(
            dict(prompt=prompt(r["inputs"]), passes=r["targets"]) for r in train
        ),
    }


def valid(x):
    return (
        type(x) is list
        and len(x) == WIDTH
        and all(type(i) is int for i in x)
        and set(x) == set(INDICES)
    )


def decode(raw):
    if type(raw) is not bytes or len(raw) > files.MAX_BYTES:
        raise ValueError("Expected at most 4 MiB of JSON Lines")
    expected = {ident(i) for i in range(N)}
    answers = {}
    lines = raw.splitlines()
    if len(lines) != N:
        raise ValueError("Supply one line per drawing")
    for n, line in enumerate(lines, 1):
        try:
            obj = parse(line) if len(line) <= 4096 else None
            if (
                type(obj) is not dict
                or set(obj) != {"id", "order"}
                or type(obj["id"]) is not str
                or obj["id"] not in expected
                or obj["id"] in answers
                or not valid(obj["order"])
            ):
                raise ValueError("Invalid test order")
        except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
            raise ValueError(f"Invalid or repeated response at line {n}") from exc
        answers[obj["id"]] = obj["order"]
    return [answers[ident(i)] for i in range(N)]


def replay(values):
    if len(values) != N or any(not valid(v) for v in values):
        raise ValueError("Need 196 complete test orders")
    return transfer.lines(dict(id=ident(i), order=v) for i, v in enumerate(values))


def margin(cases):
    orders = []
    for row in cases:
        x = row["inputs"]["estimate_udeg"]
        orders.append(sorted(INDICES, key=lambda i: min(x[i] - 20000, 40000 - x[i])))
    return orders


def plans(cases):
    doc = read("miss-orders")
    x = doc["orders"]
    if (
        doc["protocol"] != SCHEDULE
        or doc["inputs"]["reports/sign-examples.json"] != PINS["sign-examples"]
        or doc["names"] != [r["name"] for r in cases]
        or doc["carbon_sha256"] != [r["carbon_sha256"] for r in cases]
        or doc["signs"] != list(LABELS)
        or len(x) != 35
        or x["margin"] != margin(cases)
        or any(len(table) != N or not all(map(valid, table)) for table in x.values())
    ):
        raise ValueError("Changed frozen orders")
    return x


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


def truth(cases):
    forces = read("all-cuts")
    marks = outcomes(cases, forces)
    reasons = []
    for case, y in zip(cases, marks, strict=True):
        axis = forces["results"][case["name"]]["directions"]
        row = []
        for key, ok in zip(LABELS, y, strict=True):
            x = axis[key]
            if ok:
                label = "pass"
            elif not x["valid"]:
                label = "invalid"
            elif not x["returns"]:
                label = "return"
            elif x["along_mdeg"] < 20:
                label = "low"
            else:
                label = "high"
            row.append(label)
        reasons.append(row)
    return reasons


def trace(orders, reasons, valid_only):
    costs = []
    stops = []
    decisions = []
    for order, why in zip(orders, reasons, strict=True):
        if (
            not valid(order)
            or len(why) != WIDTH
            or set(why) - {"pass", "invalid", "low", "high", "return"}
        ):
            raise ValueError("Invalid order or load outcome")
        targets = {
            j
            for j, x in enumerate(why)
            if x in {"return", "low", "high"} or x == "invalid" and not valid_only
        }
        if targets:
            position = min(order.index(i) for i in targets)
            costs.append(position + 1)
            stops.append(order[position])
            decisions.append(why[order[position]])
        else:
            costs.append(WIDTH)
            stops.append(None)
            decisions.append("unknown" if "invalid" in why else "pass")
    return dict(tests=costs, first=stops, decision=decisions)


def summarize(result, control, indices):
    costs = [result["tests"][i] for i in indices]
    delta = [control["tests"][i] - result["tests"][i] for i in indices]
    return dict(
        tests=sum(costs),
        saved=len(indices) * 8 - sum(costs),
        by_budget={
            str(n): sum(result["first"][i] is not None and result["tests"][i] <= n for i in indices)
            for n in (1, 2, 4, 8)
        },
        outcomes=dict(Counter(result["decision"][i] for i in indices)),
        against_margin=dict(
            saved=sum(delta),
            fewer=sum(d > 0 for d in delta),
            more=sum(d < 0 for d in delta),
            tied=delta.count(0),
            histogram=dict(Counter(map(str, delta))),
        ),
    )


def score(orders, cases, reasons):
    if len(cases) != N or len(reasons) != N or len(orders) != N:
        raise ValueError("Expected all fresh drawings")
    groups = {"all": list(range(N))}
    groups.update({k: [i for i, r in enumerate(cases) if r["group"] == k] for k in GROUPS})
    baseline = margin(cases)
    out = {}
    for key, skip in (("study", False), ("valid_only", True)):
        actual, control = trace(orders, reasons, skip), trace(baseline, reasons, skip)
        out[key] = {k: summarize(actual, control, v) for k, v in groups.items()}
    return out


def verify(cases, reasons, tables, reference):
    if (
        reference["protocol"] != SCHEDULE
        or reference["schedule"] != PINS["miss-orders"]
        or reference["measures"] != PINS["all-cuts"]
        or reference["truth"] != reasons
        or reference["names"] != [r["name"] for r in cases]
        or len(tables) != 35
    ):
        raise ValueError("Mismatched score files")
    hashes = {}
    for method, orders in tables.items():
        raw = replay(orders)
        submitted = decode(raw)
        out = score(submitted, cases, reasons)
        for key, panels in out.items():
            if trace(submitted, reasons, key == "valid_only") != reference[key]["traces"][
                method
            ] or any(
                item != reference[key]["panels"][k]["methods"][method] for k, item in panels.items()
            ):
                raise ValueError(f"Different score for {method}")
        hashes[method] = files.digest(raw)
    return dict(checked=len(hashes), submissions=hashes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_subparsers(dest="command", required=True)
    op.add_parser("show").add_argument("index", type=int, choices=range(N), metavar="0..195")
    op.add_parser("export").add_argument("folder", type=Path)
    op.add_parser("baseline")
    for action in ("validate", "score"):
        op.add_parser(action).add_argument("submission", type=Path)
    op.add_parser("replay").add_argument("player")
    op.add_parser("verify")
    a = parser.parse_args(argv)
    try:
        train, cases = inputs()
        if a.command == "show":
            out = dict(id=ident(a.index), prompt=prompt(cases[a.index]["inputs"]))
        elif a.command == "export":
            out = files.write_new(a.folder, export(train, cases))
        elif a.command == "baseline":
            print(replay(margin(cases)).decode("ascii"), end="")
            return
        elif a.command == "verify":
            out = verify(cases, truth(cases), plans(cases), read("first-miss"))
        else:
            if a.command == "replay":
                roster = plans(cases)
                if a.player not in roster:
                    raise ValueError("Unknown schedule")
                raw = replay(roster[a.player])
            else:
                raw = files.response(a.submission)
            orders = decode(raw)
            out = dict(accepted=len(orders), sha256=files.digest(raw))
            if a.command != "validate":
                out.update(score(orders, cases, truth(cases)))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
