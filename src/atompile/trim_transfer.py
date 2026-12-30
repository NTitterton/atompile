"""Paired twist and release counts after exactly one constant-mass exchange."""

from __future__ import annotations

from . import trim_exchange as task


def key(parent, move):
    if (
        parent not in task.PARENTS
        or type(move) is not int
        or not 0 <= move < task.COUNTS[task.PARENTS.index(parent)]
    ):
        raise ValueError("Unknown transfer")
    return f"{parent}-{move:03d}"


def resolve(choices):
    if set(choices) != set(task.PARENTS):
        raise ValueError("Missing compact parent")
    result = {}
    for parent in task.PARENTS:
        assignments = choices[parent]
        moves = assignments["moves"]
        drawings = assignments["drawings"]
        if (
            set(moves) != set(task.METHODS)
            or set(drawings) != set(moves)
            or assignments["unique"] != sorted(set(moves.values()))
        ):
            raise ValueError("Incomplete nominations")
        for name in task.METHODS:
            i = moves[name]
            uid = drawings[name]
            value = (parent, i, uid)
            if result.setdefault(key(parent, i), value) != value:
                raise ValueError("Two identities for the same edit")
    if len({v[2] for v in result.values()}) != len(result):
        raise ValueError("Duplicate child on separate moves")
    return result


def reduced(row, mass):
    ds = row["directions"]
    axes = [task.service.key(a, s) for a, s in task.service.AXES]
    labels = [k for k in axes if ds[k]["passed"]]
    recovered = [k for k in axes if ds[k]["returns"]]
    if (
        set(ds) != set(axes)
        or row["mass_mDa"] != mass
        or row["nominal_pN_nm"] != task.TORQUE
        or row["passed"] is not (len(labels) == 8)
        or len(labels) != row["successes"]
        or len(recovered) != row["returned"]
        or not set(labels).issubset(recovered)
    ):
        raise ValueError("Different parent body, load or decision")
    return dict(
        passed=row["passed"],
        successes=len(labels),
        returned=len(recovered),
        labels=labels,
        returns=recovered,
        margin_mdeg=row["margin_mdeg"],
        valid=row["valid"],
    )


def contrast(before, after):
    return dict(
        delta=after["successes"] - before["successes"],
        gained=sorted(set(after["labels"]) - set(before["labels"])),
        lost=sorted(set(before["labels"]) - set(after["labels"])),
        repaired=bool(after["passed"] and not before["passed"]),
        damaged=bool(before["passed"] and not after["passed"]),
    )


def grade(choices, parents, children):
    selected = resolve(choices)
    if set(children) != set(selected):
        raise ValueError("Missing or unselected load test")
    result = {}
    for name, mass in zip(task.PARENTS, task.MASSES, strict=True):
        before = reduced(parents[name], mass)
        methods = {}
        for role in task.METHODS:
            move = choices[name]["moves"][role]
            tag = key(name, move)
            item = reduced(children[tag], mass)
            methods[role] = dict(id=tag, move=move, **item, **contrast(before, item))
        primary = methods[task.METHODS[0]]
        estimate = methods["estimate"]
        result[name] = dict(
            mass_mDa=mass,
            parent=before,
            methods=methods,
            passes=primary["passed"],
            repaired=primary["repaired"],
            vs_estimate=contrast(estimate, primary),
            same_as_estimate=primary["id"] == estimate["id"],
            winners=[k for k, v in methods.items() if v["passed"]],
        )
    return dict(
        distinct=len(selected),
        drawings=result,
        passed=sum(e["passes"] for e in result.values()),
        repaired=sum(e["repaired"] for e in result.values()),
    )
