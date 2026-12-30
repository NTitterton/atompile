"""Return to the original patch after all load directions, starting from a fresh zero."""

from __future__ import annotations

import numpy as np

from . import return_scores as g
from . import rim_patch as patch

task, s = g.task, g.s
PIN = "bed3642a3b002c2b235dca4316f81876b1e1fb8ff45af8f91a464c92229eb93b"
MOVES = (16, 19, 20, 87)


def select(spec, first, previous):
    radius = spec["radius"]
    if (
        spec["moves"] != list(MOVES)
        or radius != 0.25
        or spec["levels"] != task.LEVELS
        or spec["pair_mDa"] != task.MASS
        or len(previous["rows"]) != task.TOTAL
        or len(first["readings"]) != task.TOTAL
    ):
        raise ValueError("Wrong references or launch list")
    selected = []
    for i, (row, trial) in enumerate(zip(previous["rows"], first["readings"], strict=True)):
        if i != row["move"] or trial["passed"] != row["passed"]:
            raise ValueError("Changed return verdicts")
        if (
            all(patch.label(row["states"][k], radius) == "A" for k in (patch.ZERO, patch.OFF))
            and row["valid"]
            and row["passed"]
        ):
            selected.append(i)
    if tuple(selected) != MOVES or set(selected) & set(first["finalists"]):
        raise ValueError("All four exceptions must be independent of the shortlist")
    return selected


def entries(row):
    yield "zero", "zero.bin", row["zero"]["record"]
    for pair, sign in s.AXES:
        tag = s.key(pair, sign)
        item = row["loads"][tag]
        path = f"{pair}/{sign * row['magnitude']}"
        yield tag, path + ".bin", item["record"]
        back = item["release"]
        yield tag + ".off", path + ".off.bin", back["record"] if back else None


def lengths(item, sha):
    if set(item) != {"xyz", "state"} or item["state"] != sha:
        raise ValueError("Wrong state reference")
    x = np.asarray(item["xyz"], dtype=np.float64)
    if x.shape != (29, 3):
        raise ValueError("Need the 29 selected sites")
    return patch.lengths(x)


def markers(plan, ref):
    if set(ref) != {"zero", "release"}:
        raise ValueError("Need both parent shapes")
    a, b = [lengths(ref[k], plan[k]) for k in ("zero", "release")]
    if abs(float(np.sqrt(np.mean((b - a) ** 2))) - plan["scale_A"]) > 1e-12:
        raise ValueError("Wrong A to B distance")
    return a, b


def inspect(row, points, a, b):
    expected = {tag: rec for tag, _, rec in entries(row) if rec is not None}
    if set(points) != set(expected):
        raise ValueError("Patch measurements do not match the force record")
    out = {}
    for tag, _, rec in entries(row):
        d = None if rec is None else patch.compare(a, b, lengths(points[tag], rec["state_sha256"]))
        out[tag] = dict(shape=patch.label(d, 0.25), distance=d)
    return out


def assess(body, shapes, original):
    cases = g.earlier.cycles(body)
    results = g.compare(original, body)
    keep = []
    changed = []
    on = []
    margins = []
    for (level, tag), item in cases.items():
        key = f"{level}.{tag}"
        local = shapes[level]
        if local["zero"]["shape"] != "A":
            raise ValueError("Changed initial state for selected edit")
        if local[tag + ".off"]["shape"] != "A":
            changed.append(key)
        elif item["passed"]:
            keep.append(key)
        if local[tag]["shape"] == "A":
            on.append(key)
        if item["valid"]:
            margins.append(item["margin_mdeg"])
    return dict(
        **results,
        unloaded_A_pass=len(keep),
        other_or_missing=changed,
        loaded_A=len(on),
        min_resolved_margin_mdeg=min(margins, default=None),
        steady=results["full"] and len(keep) == 24,
    )


def grade(
    spec, drawing, first, previous, plan, initial, baseline, profiles, fields, limits, archive
):
    rows = archive["records"]
    selected = select(spec, first, previous)
    names = {g.name(drawing, i) for i in selected}
    if (
        set(archive) != {"records", "patches", "parent"}
        or set(profiles) != names
        or any(
            set(t) != set(task.LEVELS) or any(set(row) != names for row in t.values())
            for t in (rows, archive["patches"])
        )
    ):
        raise ValueError("Need all selected service trials")
    a, b = markers(plan, archive["parent"])
    original = task.identify(baseline)
    outcomes = {}
    for i in selected:
        sha = g.name(drawing, i)
        items, shapes = {}, {}
        start = initial[sha]
        expected = previous["rows"][i]
        if expected["gear"] != sha:
            raise ValueError("Changed drawing")
        for level, n in task.LEVELS.items():
            row = rows[level][sha]
            if (
                row["plan"] != PIN
                or row["level"] != level
                or row["name"] != sha
                or row["zero"] != start["zero"]
            ):
                raise ValueError("Different assignment or zero")
            items[level] = s.evaluate(row, n, profiles[sha], fields, limits)
            shapes[level] = inspect(row, archive["patches"][level][sha], a, b)
        high = rows[g.LEVEL][sha]
        if (
            start["loads"][g.TAG] != high["loads"][g.TAG]
            or first["readings"][i] != items[g.LEVEL]["directions"][g.TAG]
        ):
            raise ValueError("Changed first load")
        for tag, old in expected["states"].items():
            actual = shapes[g.LEVEL][tag]["distance"]
            if any(abs(actual[k] - old[k]) > 1e-12 for k in ("A", "B", "progress")):
                raise ValueError("Changed shape on original load")
        body = s.group(items, task.LEVELS)
        result = assess(body, shapes, original)
        outcomes[str(i)] = dict(carbon_sha256=sha, assessment=result, shapes=shapes, **body)
    return dict(
        tests=96,
        seen=4,
        fresh=92,
        steady=[i for i in selected if outcomes[str(i)]["assessment"]["steady"]],
        full=[i for i in selected if outcomes[str(i)]["full"]],
        bodies=outcomes,
    )
