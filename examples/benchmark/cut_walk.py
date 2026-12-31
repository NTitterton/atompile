"""AtomBench Cut Walk. Change one cut after seeing eight signed test results.

Use from the source tree or with AtomBench 1.0 on PYTHONPATH. This module needs
only the standard library and the competition files. The catalog and observe
commands work without measurements. Send the contestant one request at a time.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

from atombench import files, transfer
from atompile.practice import parse

ROOT = Path(__file__).resolve().parents[2] / "reports"
PINS = {
    "all-cuts-ranks": "7fcbc2d3bfda79000a6e20131112d291591b395b5712df09d58a0cc12f5f27b4",
    "cut-recipe": "e9f9dc7a9fef77d57752fdcdde0f8eff26e9349f4fa138a2b504d941a5cf122d",
    "sign-examples": "705a140eecdd44e1d5dad58e95ebebbbfa6808b1f6e25165f0d86865f2a8fa33",
}
LABELS = ("04+", "04-", "15+", "15-", "26+", "26-", "37+", "37-")
MASS = dict(one=122196375, two=122098271, three=122000167, four=121998151)
COMPONENTS = dict(one=[5], two=[35], three=[77], four=[34, 33, 12])
EDGES = dict(one=10, two=223, three=513, four=281)
N = 196
SWAPS = 3
LIMIT = 8_000_000
RULES = (
    "Return one legal gear name. Exchange one path at the same mass as the current wheel. "
    "Never revisit a tested drawing. Keep the largest number of signed passes anywhere along the path, "
    "including the start. Try to pass all eight. The estimates are in millionths of a degree. "
    "Each separate 1070 pN nm test must settle undamaged, twist between 20000 and 40000 inclusive "
    "in the tested direction and recover on release. Only observed bits are results."
)


def read(name, pin):
    path = ROOT / (name + ".json")
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Missing or oversized input")
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT or not pin or files.digest(raw) != pin:
        raise ValueError("Different " + name + " file")
    return parse(raw)


def components(gear):
    remaining = set(gear)
    out = {g: [] for g in MASS}
    while remaining:
        root = min(remaining)
        group = gear[root]["group"]
        frontier = [root]
        part = []
        remaining.remove(root)
        while frontier:
            node = frontier.pop()
            part.append(node)
            for k in gear[node]["neighbors"]:
                if k in remaining:
                    frontier.append(k)
                    remaining.remove(k)
        out[group].append(sorted(part))
    return {k: sorted(v, key=lambda x: (-len(x), x[0])) for k, v in out.items()}


def build(ranks, recipe, examples):
    pool = ranks["jobs"]
    rows = examples["evaluation"]
    names = [q["name"] for q in rows]
    if (
        len(pool) != 207
        or len(rows) != N
        or tuple(examples["labels"]) != LABELS
        or names != sorted(k for k, v in pool.items() if v["nominated"] is False)
        or set(names) & {r["name"] for r in examples["training"]}
        or len({r["carbon_sha256"] for r in rows}) != N
        or set(recipe["references"]) != set(pool)
    ):
        raise ValueError("Expected 196 distinct fresh wheels")
    gear = {}
    for row in rows:
        name = row["name"]
        info = pool[name]
        paths = info["paths"]
        group = info["group"]
        x = row["inputs"]
        if (
            set(row) != {"group", "name", "carbon_sha256", "inputs"}
            or set(x) != {"estimate_udeg", "mass_mDa", "nominal_pN_nm"}
            or group not in MASS
            or row["group"] != group
            or row["carbon_sha256"] != info["carbon_sha256"]
            or len(paths) != list(MASS).index(group) + 1
            or sorted(set(paths)) != paths
            or any(type(i) is not int or not 0 <= i < 20 for i in paths)
            or name != group + "-" + "-".join(f"{i:02d}" for i in paths)
            or type(x["mass_mDa"]) is not int
            or x["mass_mDa"] != MASS[group]
            or x["nominal_pN_nm"] != 1070
            or len(x["estimate_udeg"]) != 8
            or any(type(v) is not int or not 1000 <= v <= 99999 for v in x["estimate_udeg"])
        ):
            raise ValueError("Changed drawing or spring forecast")
        gear[name] = dict(
            group=group, paths=paths.copy(), estimate_udeg=x["estimate_udeg"].copy(), neighbors=[]
        )
    edges = Counter()
    for a, b in combinations(gear, 2):
        x, y = gear[a], gear[b]
        group = x["group"]
        if group != y["group"]:
            continue
        left, right = set(x["paths"]), set(y["paths"])
        if len(left - right) == 1:
            (ia,) = left - right
            (ib,) = right - left
            if len(recipe["chains"][ia]) != len(recipe["chains"][ib]):
                raise ValueError("Substitution changes the carbon count")
            x["neighbors"].append(b)
            y["neighbors"].append(a)
            edges[group] += 1
    parts = components(gear)
    if (
        edges != EDGES
        or {k: list(map(len, v)) for k, v in parts.items()} != COMPONENTS
        or any(r["neighbors"] != sorted(set(r["neighbors"])) for r in gear.values())
    ):
        raise ValueError("Changed swap graph")
    return dict(
        version="cut-walk-1",
        rules=RULES,
        swaps=SWAPS,
        labels=list(LABELS),
        mass_mDa=MASS,
        gears=gear,
        components=parts,
    )


def catalog():
    return build(*(read(k, pin) for k, pin in PINS.items()))


def legal(board, route):
    """Validate an entire history, then give the available actions in name order."""
    gears = board["gears"]
    if (
        type(route) is not list
        or not 1 <= len(route) <= SWAPS + 1
        or any(type(k) is not str or k not in gears for k in route)
    ):
        raise ValueError("Use one starting drawing and at most three exchanges")
    if len(set(route)) != len(route) or any(
        b not in gears[a]["neighbors"] for a, b in zip(route, route[1:], strict=False)
    ):
        raise ValueError("Repeated wheel or illegal exchange")
    return (
        [] if len(route) > SWAPS else [v for v in gears[route[-1]]["neighbors"] if v not in route]
    )


def bits(value):
    if type(value) is not str or len(value) != 8 or set(value) - {"0", "1"}:
        raise ValueError("Supply eight observed pass bits in signed order")
    return value


def turn(board, route, readings):
    """Build a clean observation from the measured prefix only. No answer table required."""
    options = legal(board, route)
    if type(readings) is not list or len(readings) != len(route):
        raise ValueError("One reading required for every wheel tried")
    rows = board["gears"]

    def features(k):
        return dict(
            gear=k, paths=rows[k]["paths"].copy(), estimate_udeg=rows[k]["estimate_udeg"].copy()
        )

    history = [dict(**features(k), passes=bits(v)) for k, v in zip(route, readings, strict=True)]
    current = rows[route[-1]]
    actions = []
    for name in options:
        old, new = set(current["paths"]), set(rows[name]["paths"])
        (restored,) = old - new
        (cut,) = new - old
        actions.append(dict(**features(name), restore=restored, cut=cut))
    return dict(
        rules=RULES,
        labels=list(LABELS),
        mass_mDa=MASS[current["group"]],
        history=history,
        best=max(x.count("1") for x in readings),
        remaining=SWAPS + 1 - len(route),
        terminal=not options,
        actions=actions,
    )


def play(board, answers, start, actor):
    """The actor receives only the public view of this episode."""
    route = [start]
    while True:
        state = turn(board, route, [answers[k] for k in route])
        if state["terminal"]:
            return dict(start=start, moves=route[1:])
        name = actor(state)
        if type(name) is not str or name not in legal(board, route):
            raise ValueError("Policy chose an unavailable exchange")
        route.append(name)


def responses(board, raw):
    if not isinstance(raw, bytes) or not raw or len(raw) > 1_000_000:
        raise ValueError("Expected a bounded JSONL submission")
    lines = raw.splitlines()
    if len(lines) != len(board["gears"]) or any(not q or len(q) > 1024 for q in lines):
        raise ValueError("One short submission row per starting wheel")
    out = {}
    for line in lines:
        row = parse(line)
        if (
            type(row) is not dict
            or set(row) != {"start", "moves"}
            or type(row["start"]) is not str
            or row["start"] in out
            or type(row["moves"]) is not list
        ):
            raise ValueError("Malformed or duplicate episode")
        k = row["start"]
        route = [k, *row["moves"]]
        if legal(board, route):
            raise ValueError("Stopped while an exchange was available")
        out[k] = route
    if set(out) != set(board["gears"]):
        raise ValueError("Missing starting wheel")
    return out


def summarize(paths, counts):
    best = [max(counts[k] for k in path) for path in paths]
    initial = [counts[path[0]] for path in paths]
    success = [b == 8 for b in best]
    return dict(
        episodes=len(paths),
        initial=sum(initial),
        best=sum(best),
        gain=sum(best) - sum(initial),
        improved=sum(b > a for a, b in zip(initial, best, strict=True)),
        complete=sum(success),
        new_complete=sum(success) - initial.count(8),
        trapped=sum(len(path) < SWAPS + 1 for path in paths),
        by_budget=[
            sum(max(counts[k] for k in path[:t]) for path in paths) for t in range(1, SWAPS + 2)
        ],
    )


def score(board, answers, raw):
    routes = responses(board, raw)
    totals = {k: bits(answers[k]).count("1") for k in board["gears"]}
    return {
        group: summarize(
            [routes[k] for k, r in board["gears"].items() if r["group"] == group], totals
        )
        for group in MASS
    }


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


def answer_key(board, pin):
    if not pin:
        raise ValueError("Provide a trusted SHA-256 for the signed results")
    record = read("all-cuts", pin)
    examples = read("sign-examples", PINS["sign-examples"])["evaluation"]
    if (
        record["version"] != "all-cuts-1"
        or record["ranks"] != PINS["all-cuts-ranks"]
        or sorted(board["gears"]) != [q["name"] for q in examples]
        or len(set(record["reused"])) != 11
        or len(record["results"]) != 207
    ):
        raise ValueError("Changed force study")
    result = outcomes(examples, record)
    return {k: "".join(map(str, v)) for k, v in zip(sorted(board["gears"]), result, strict=True)}


def spring(state):
    """One simple chooser. Its only input is the request sent to the contestant."""

    def key(r):
        return max(r["estimate_udeg"]), r["gear"]

    return min(state["actions"], key=key)["gear"]


def episode(board, answers, actor):
    """Run a stateless decision function on every possible start."""
    return transfer.lines(play(board, answers, k, actor) for k in sorted(board["gears"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    cmds = ap.add_subparsers(dest="mode", required=True)
    cmd = cmds.add_parser("catalog", help="Export just the legal moves and estimates")
    cmd.add_argument("folder", type=Path)
    cmd = cmds.add_parser("observe", help="Form a request using supplied or recorded observations")
    cmd.add_argument("route", nargs="+")
    state = cmd.add_mutually_exclusive_group(required=True)
    state.add_argument("--bits", nargs="+")
    state.add_argument("--forces")
    cmd = cmds.add_parser("example", help="Write a submission from the smallest peak rule")
    cmd.add_argument("--forces", required=True)
    cmd.add_argument("path", type=Path)
    cmd = cmds.add_parser("score", help="Grade all 196 paths in a JSONL submission")
    cmd.add_argument("--forces", required=True)
    cmd.add_argument("path", type=Path)
    args = ap.parse_args(argv)
    board = catalog()
    if args.mode == "catalog":
        result = files.write_new(
            args.folder,
            {
                "catalog.json": files.encode(board) + b"\n",
                "Diamond_Machine_Parts.LICENSE": files.read(files.CREDIT),
            },
        )
    elif args.mode == "observe":
        legal(board, args.route)
        if args.bits is None:
            observations = answer_key(board, args.forces)
            answers = [observations[k] for k in args.route]
        else:
            answers = args.bits
        result = turn(board, args.route, answers)
    else:
        answers = answer_key(board, args.forces)
        if args.mode == "example":
            raw = episode(board, answers, spring)
            result = score(board, answers, raw)
            with args.path.open("xb") as handle:
                handle.write(raw)
        else:
            if args.path.is_symlink():
                ap.error("Expected a regular submission file")
            result = score(board, answers, files.response(args.path))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
