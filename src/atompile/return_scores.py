"""Grade a novel edit by the one known failure and all remaining cycles."""

from __future__ import annotations

from . import prepared_gears as earlier
from . import return_exchange as task
from . import service_loads as s

PAIR, SIGN = "04", -1
LEVEL, TAG = task.FAILED
N = task.LEVELS[LEVEL]
SIZE = 7310 + 3584


def name(drawing, i):
    if type(i) is not int or not 0 <= i < task.TOTAL:
        raise ValueError("Unknown physical option")
    return drawing["children"][i]["carbon_sha256"]


def profile(child, calibration):
    """Predict using this child's spring network and the original two calibrators."""
    k = dict(zip(s.PAIRS, child["k_A2"], strict=True))
    estimates = {}
    for pair, sign in s.AXES:
        axis = s.key(pair, sign)
        val, extra = s.response(k[pair], *(calibration[key][axis] for key in s.CALIBRATION))
        estimates[axis] = dict(deflection_mdeg=val, extrapolated=extra)
    return dict(mass_mDa=task.MASS, follower_atoms=SIZE, estimates=estimates)


def one(row, settings, fields, limits):
    """Apply the corresponding Service Loads rule to exactly one push and release."""
    if (
        row["level"] != LEVEL
        or row["magnitude"] != N
        or set(row["loads"]) != {TAG}
        or fields[PAIR]["shares"] != s.op.layout(PAIR)
    ):
        raise ValueError("Wrong push")
    zero = row["zero"]
    status = s.arc.point(zero, 0, limits)
    entry = row["loads"][TAG]
    if status == "stopped" and entry["record"] is not None:
        raise ValueError("Cannot push a missing reference")
    frame = {**fields[PAIR], **settings["estimates"][TAG]}
    test = s.rt.one(zero["record"], entry, SIGN * N, frame, limits)
    if status != "resolved":
        test.update(passed=False, returns=False, error_mdeg=None)
    valid = status == "resolved" and test["status"] == "resolved"
    return dict(
        **test,
        valid=valid,
        predicted=s.margin(test["estimate_mdeg"]) >= 0,
        margin_mdeg=s.margin(test["along_mdeg"]) if valid else None,
    )


def summarize(results):
    """Keep invalid outcomes and separate hitting the band from recovering."""
    if set(results) != set(range(task.TOTAL)):
        raise ValueError("Need all physical trades")

    def category(test):
        if not test["valid"]:
            return "unresolved"
        if test["margin_mdeg"] < 0:
            return "outside" if test["returns"] else "outside_and_no_return"
        return "passed" if test["returns"] else "no_return"

    classes = ("passed", "no_return", "outside", "outside_and_no_return", "unresolved")
    totals = dict.fromkeys(classes, 0)
    for d in results.values():
        label = category(d)
        if (label == "passed") != d["passed"]:
            raise ValueError("Inconsistent return decision")
        totals[label] += 1
    return totals


def screen(drawing, picks, pin, profiles, rows, fields, limits):
    task.inspect(drawing)
    if set(rows) != set(profiles) or len(rows) != task.TOTAL:
        raise ValueError("Incomplete measurements")
    moves = picks["primary"]["moves"]
    if set(moves) != set(task.contest.METHODS) or sorted(set(moves.values())) != picks["unique"]:
        raise ValueError("Changed player nominations")
    results = {}
    for i in range(task.TOTAL):
        sha = name(drawing, i)
        row = rows[sha]
        if row["plan"] != pin or row["name"] != sha:
            raise ValueError("Mismatched screen")
        results[i] = one(row, profiles[sha], fields, limits)
    extra = task.additions(drawing, picks["unique"], results)
    return dict(
        counts=summarize(results),
        nominations=moves,
        passed={k: results[i]["passed"] for k, i in moves.items()},
        reversed={k: results[i]["passed"] for k, i in picks["reversed"]["moves"].items()},
        extra=extra,
        finalists=sorted({*picks["unique"], *extra.values()}),
        readings=[results[i] for i in range(task.TOTAL)],
    )


def compare(original, body):
    old, new = earlier.cycles(original), earlier.cycles(body)
    if set(old) != set(new) or len(old) != 24:
        raise ValueError("Missing service cases")
    failures = [f"{level}.{k}" for (level, k), t in new.items() if not t["passed"]]
    lost = [
        f"{level}.{k}"
        for (level, k), t in new.items()
        if old[level, k]["passed"] and not t["passed"]
    ]
    recovered = new[task.FAILED]["passed"]
    passed = 24 - len(failures)
    if body["full"] != (passed == 24) or passed != 23 + int(recovered) - len(lost):
        raise ValueError("Inconsistent complete test")
    return dict(
        passed=passed,
        recovered=recovered,
        lost=lost,
        failures=failures,
        returned=sum(int(t["returns"]) for t in new.values()),
        valid=sum(int(t["valid"]) for t in new.values()),
        full=body["full"],
    )


def complete(drawing, first, first_rows, old, pin, profiles, rows, fields, limits):
    original = task.identify(old)
    selected = first["finalists"]
    expected = {name(drawing, i) for i in selected}
    if (
        set(rows) != set(s.LEVELS)
        or set(profiles) != expected
        or any(set(q) != expected for q in rows.values())
        or selected != sorted({*first["nominations"].values(), *first["extra"].values()})
    ):
        raise ValueError("Different final trials")
    outcomes = {}
    for i in selected:
        sha = name(drawing, i)
        items = {}
        for level, n in task.LEVELS.items():
            row = rows[level][sha]
            if row["plan"] != pin or row["level"] != level or row["name"] != sha:
                raise ValueError("Different assignment")
            items[level] = s.evaluate(row, n, profiles[sha], fields, limits)
        start, again = first_rows[sha], rows[LEVEL][sha]
        if (
            start["zero"] != again["zero"]
            or start["loads"][TAG] != again["loads"][TAG]
            or first["readings"][i] != items[LEVEL]["directions"][TAG]
        ):
            raise ValueError("First trial disagrees with the complete test")
        body = s.group(items, task.LEVELS)
        outcomes[str(i)] = dict(carbon_sha256=sha, assessment=compare(original, body), **body)

    def by_role(data):
        return {k: dict(move=i, **outcomes[str(i)]["assessment"]) for k, i in data.items()}

    result = by_role(first["nominations"])
    extra = by_role(first["extra"])
    return dict(
        mass_mDa=task.MASS,
        torques=task.LEVELS,
        tests=24 * len(selected),
        original=compare(original, original),
        primary=result["league"]["full"],
        methods=result,
        feedback=extra,
        full=[i for i in selected if outcomes[str(i)]["full"]],
        bodies=outcomes,
    )
