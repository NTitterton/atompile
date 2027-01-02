"""Portable scoring for pass/fail forecasts on a fixed set of neighboring tooth cuts."""

from __future__ import annotations

import gzip
import io
import json
from itertools import product

from atombench import files
from atompile.practice import parse

SUPPORT = ("000", "011", "101", "112", "201", "210", "303", "313")
CODES = tuple("".join(k) for k in product("0123", "01", "0123"))
LOADS = (925, 925.925, 929.625)
PLAYERS = ("base", "supervised", "fixed", "league", "always-pass", "always-fail", "neighbor")
MODES = ("examples", "rule")
N = 1536
STEPS = ("5fs", "1.25fs")
PANELS = tuple(product(range(16), range(3), "01"))


def official(root, filename, pin):
    path = root / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked report")
    body = files.response(path)
    if files.digest(body) != pin:
        raise ValueError("Different registered file " + filename)
    if filename.endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as archive:
            body = archive.read(22_000_001)
            if len(body) > 22_000_000:
                raise ValueError("Excessive launch file")
    return json.loads(body)


def layout(plan):
    forms = plan["templates"]
    if (
        len(forms) != 16
        or len(set(forms)) != 16
        or any(
            type(q) is not str
            or len(q) != 16
            or q[8:11] != "XYZ"
            or set(q[:8] + q[11:]) - set("0123")
            for q in forms
        )
    ):
        raise ValueError("Need all sixteen backgrounds")
    names = [[s.replace("XYZ", c) for c in CODES] for s in forms]
    if plan["words"] != names:
        raise ValueError("Mismatched intervention order")
    return forms


def questions(plan, history, mode="examples"):
    """One natural-order surface for each problem. Independent of the test outcomes."""
    forms = layout(plan)
    if mode not in MODES or set(history) != set(SUPPORT):
        raise ValueError("Invalid instructions or missing examples")
    rows = []
    for j, brake, b in PANELS:
        digits = [c for c in CODES if c[1] == b]
        row = dict(
            id=f"neighbor.{j:02d}.{brake}.{b}",
            background=j,
            brake=LOADS[brake],
            wheel=forms[j].replace("XYZ", "X" + b + "Y"),
            cuts=digits,
            earlier={c: int(history[c][brake]) for c in SUPPORT},
        )
        if mode == "rule":
            row["rule"] = (
                "For ABC, predict pass if C is 2 or 3. Also pass if C is 1, B is 0, "
                "and either the brake is 925 or it is 925.925 and A is 2. Otherwise fail."
            )
        rows.append(row)
    return rows


def historical(plan, records):
    """Read the examples from the original measurements at this opening."""
    seen = {k: [set() for _ in LOADS] for k in SUPPORT}
    for names in plan["assignments"]:
        for w in names:
            key = w[8:11]
            if key not in seen:
                continue
            values = {tuple(z["key"]): z["ok"] for z in records[w]}
            for ell in range(3):
                for h in STEPS:
                    ok = values[ell + 2, 0, h]
                    if type(ok) is not bool:
                        raise ValueError("Invalid earlier grade")
                    seen[key][ell].add(ok)
    if any(len(group) != 1 for record in seen.values() for group in record):
        raise ValueError("Earlier measurements disagree or are absent")
    return {k: [next(iter(s)) for s in v] for k, v in seen.items()}


def decisions(plan, records):
    layout(plan)
    expected = {w for family in plan["words"] for w in family}
    if set(records) != expected or len(records) != 512:
        raise ValueError("One set of launches per wheel required")
    outcome = []
    grid_changes = 0
    for family in plan["words"]:
        for w in family:
            grades = {tuple(z["key"]): z["ok"] for z in records[w]}
            if (
                len(records[w]) != 6
                or set(grades) != set(product((2, 3, 4), (0,), STEPS))
                or any(type(x) is not bool for x in grades.values())
            ):
                raise ValueError("Missing or unrecognized trial")
            for i in range(2, 5):
                a, b = (grades[i, 0, h] for h in STEPS)
                grid_changes += a != b
                outcome.append("1" if a and b else "0")
    return "".join(outcome), grid_changes


def check(s):
    if type(s) is not str or len(s) != N or set(s) - set("01"):
        raise ValueError("Expected 1,536 pass or fail decisions")
    return s


def indices(j, ell, b):
    return [(j * 32 + k) * 3 + ell for k, c in enumerate(CODES) if c[1] == b]


def encode(answers):
    check(answers)
    return b"".join(
        files.encode(
            dict(
                id=f"neighbor.{j:02d}.{ell}.{b}",
                answer="".join(answers[i] for i in indices(j, ell, b)),
            )
        )
        + b"\n"
        for j, ell, b in PANELS
    )


def decode(data):
    if type(data) is not bytes or len(data) > 200_000 or len(data.splitlines()) != 96:
        raise ValueError("Supply one JSON line per panel")
    expected = {f"neighbor.{j:02d}.{ell}.{b}": indices(j, ell, b) for j, ell, b in PANELS}
    result = [""] * N
    for i, line in enumerate(data.splitlines(), 1):
        try:
            obj = parse(line.decode("utf8")) if len(line) <= 1024 else None
            if (
                not isinstance(obj, dict)
                or set(obj) != {"id", "answer"}
                or type(obj["id"]) is not str
            ):
                raise ValueError
            slots = expected.pop(obj["id"])
            bits = obj["answer"]
            if type(bits) is not str or len(bits) != 16 or set(bits) - set("01"):
                raise ValueError
        except (ValueError, KeyError, RecursionError) as exc:
            raise ValueError(f"Expected a new panel and 16 binary digits on line {i}") from exc
        for k, digit in zip(slots, bits, strict=True):
            result[k] = digit
    return check("".join(result))


def assigned(player, mode, report):
    if player not in PLAYERS or mode not in MODES:
        raise ValueError("Unknown model or panel")
    if player == "always-pass":
        return "1" * N
    if player == "always-fail":
        return "0" * N
    if player == "neighbor":
        values = []
        for code in CODES:
            a, b, c = code
            if c in "23":
                response = "111"
            elif c == "1" and b == "0":
                response = "110" if a == "2" else "100"
            else:
                response = "000"
            values.append(response)
        return "".join(values) * 16
    return check(report["panels"][player][mode]["answers"])


def which(name):
    if name not in ("all", "shown", "held"):
        raise ValueError("Unknown sample")
    return [
        k for k in range(N) if name == "all" or (CODES[k // 3 % 32] in SUPPORT) == (name == "shown")
    ]


def grades(y, pred, ids):
    total = len(ids)
    positives = sum(y[i] == "1" for i in ids)
    called = sum(pred[i] == "1" for i in ids)
    true = sum(y[i] == pred[i] == "1" for i in ids)
    missed = positives - true
    false_call = called - true
    correct = total - missed - false_call
    return dict(
        total=total,
        passes=positives,
        called=called,
        correct=correct,
        accuracy=correct / total,
        passes_found=true,
        failures_found=correct - true,
        missed_pass=missed,
        false_pass=false_call,
    )


def score(y, pred):
    check(y)
    check(pred)
    results = {}
    for sample in ("all", "shown", "held"):
        ids = which(sample)
        results[sample] = dict(
            **grades(y, pred, ids),
            by_brake=[grades(y, pred, [k for k in ids if k % 3 == i]) for i in range(3)],
            by_background=[sum(y[k] == pred[k] for k in ids if k // 96 == j) for j in range(16)],
        )
    return results


def compare(y, a, b):
    check(y)
    check(a)
    check(b)
    ids = which("held")
    gains = sum(a[k] == y[k] != b[k] for k in ids)
    losses = sum(a[k] != y[k] == b[k] for k in ids)
    return dict(
        cases=len(ids),
        gain=gains,
        loss=losses,
        same=len(ids) - gains - losses,
        net=gains - losses,
        by_background=[
            sum((a[k] == y[k]) - (b[k] == y[k]) for k in ids if k // 96 == j) for j in range(16)
        ],
    )


def evaluate(plan, records, forecast):
    y, changed = decisions(plan, records)
    report = {}
    changes = {}
    for mode in MODES:
        values = {k: assigned(k, mode, forecast) for k in PLAYERS}
        report[mode] = {k: score(y, v) for k, v in values.items()}
        changes[mode] = {
            k: compare(y, values["league"], v) for k, v in values.items() if k != "league"
        }
    shifts = {
        k: compare(y, assigned(k, "rule", forecast), assigned(k, "examples", forecast))
        for k in PLAYERS[:4]
    }
    return dict(
        steps_disagree=changed,
        players=report,
        pairs=changes,
        hint=shifts,
        primary=changes["examples"]["base"],
        reference=files.digest(y.encode()),
    )
