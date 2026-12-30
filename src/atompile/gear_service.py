"""Replay paired launches and static compliance of the same drawings on ordinary CPUs."""

from __future__ import annotations

import hashlib
import json

from . import crossed_scores as scores
from . import load_tables as joined
from . import service_loads as force
from . import tooth_launches as flight

grid, st, encode = scores.grid, joined.st, flight.encode
NAME = "gear-service"
DIRECTORY = joined.root(NAME)
PARENTS = grid.parents.NAMES
LOW = {grid.CONTROL + "-" + key: word for key, word in grid.PROGRAMS.items()}
GROUPS = {"parents": PARENTS, "crossed": grid.NAMES, "lower": tuple(sorted(LOW))}
PLANS = {
    "base": "rules-five-loads",
    "parent": "rules-service-motion",
    "rules": "rules-crossed-gears",
    "fixture": "crossed-gears-plan",
    "original": "service-loads",
    "source": "rim-limits-dataset",
    "controls": "tooth-patterns",
    "prediction": "motion-proposals",
    "uniform": "tooth-motion",
    "indexed": "motion-trials",
    "parents": "service-motion",
    "crossed": "crossed-motion",
    "loads": "crossed-loads",
    "summary": "crossed-gears",
    "paths": "load-paths-plan",
    "opposed": "opposed-loads-plan",
}
COUNTS = dict(
    plans=dict(settings=len(PLANS)),
    rotors=dict(geometry=19),
    trials=dict(crossed=6),
    loads=dict(parents=96, crossed=48),
    launches={k: len(v) * 256 for k, v in GROUPS.items()},
    paired={k: len(v) * 128 for k, v in GROUPS.items()},
    scores=dict(middle=54),
)
COMPANION = "749d487e0605e9ce777fa733066ac38b2eefff34299d1ec6d9caadf323cb6b5f"


def evidence(root=DIRECTORY, *, sha256=None):
    return joined.snapshot(root, NAME, sha256, COUNTS, {"crossed": 102})


def settings(d):
    return grid.settings(d["rules"], d["base"], d["parent"])


def check(d, pins):
    settings(d)
    assignments = d["fixture"]
    grid.check_geometry(
        assignments["drawings"], d["controls"]["drawings"][grid.PROGRAMS["uniform"]]["drawing"]
    )
    if (
        assignments["rules"] != pins["rules"]
        or d["source"]["sha256"] != COMPANION
        or d["source"]["sources"]["service-loads.json"] != pins["original"]
        or d["rules"]["sources"]["reports/service-loads.json"] != pins["original"]
        or d["rules"]["sources"]["configs/service-motion.json"] != pins["parent"]
        or d["rules"]["sources"]["configs/five-loads.json"] != pins["base"]
        or d["rules"]["sources"]["reports/tooth-patterns.json"] != pins["controls"]
        or d["rules"]["sources"]["reports/motion-proposals.json"] != pins["prediction"]
        or d["rules"]["sources"]["reports/load-paths-plan.json"] != pins["paths"]
        or d["rules"]["sources"]["reports/opposed-loads-plan.json"] != pins["opposed"]
        or d["uniform"]["patterns"] != pins["controls"]
    ):
        raise ValueError("Different gear sources")
    for k, word in LOW.items():
        row = (
            d["controls"]["drawings"][word]["drawing"]
            if word == grid.PROGRAMS["uniform"]
            else d["prediction"]["drawings"][word]
        )
        if assignments["drawings"][k] != dict(row, name=k, word=word):
            raise ValueError("Different gear at the lower load")
    if not all(k in d for k in ("indexed", "parents", "crossed", "loads", "summary")):
        return
    results = d["summary"]
    if (
        d["indexed"]["selection"] != pins["prediction"]
        or d["indexed"]["reference"] != pins["uniform"]
        or d["parents"]["rules"] != pins["parent"]
        or d["parents"]["static"] != grid.parents.static(d["parent"], d["original"])
        or dict(d["crossed"]["drawings"]) != assignments["drawings"]
        or any(
            d[k]["plan"] != pins["fixture"] or d[k]["rules"] != pins["rules"]
            for k in ("loads", "crossed", "summary")
        )
        or results["original"] != pins["uniform"]
        or results["sources"]
        != {
            "reports/" + PLANS[k] + ".json": pins[k]
            for k in ("indexed", "parents", "crossed", "loads")
        }
    ):
        raise ValueError("Mismatched parent or crossed measurements")


def plans(db):
    d, pins = joined.documents(db, PLANS)
    check(d, pins)
    return d, pins


def drawings(d, part):
    if part not in GROUPS:
        raise ValueError("Select parents, crossed or lower")
    plan = d["parents" if part == "parents" else "fixture"]["drawings"]
    return {n: plan[n] for n in GROUPS[part]}


def inventory(db, d=None):
    if d is None:
        d, _ = plans(db)
    stock = st.inventory(db)
    if set(stock) != {"S8", *PARENTS, *grid.NAMES}:
        raise ValueError("Incorrect gear inventory")
    driver = flight.signature(stock["S8"])
    for part in ("parents", "crossed"):
        for gear, x in drawings(d, part).items():
            item = stock[gear]
            if (
                item["pair_mDa"] != x["mass_mDa"]
                or len(item["atomic_numbers"]) != x["follower_atoms"]
                or flight.signature(item) != x["follower"]
                or x["driver"] != driver
                or part == "parents"
                and x["name"] != d["parent"]["drawings"][gear]["key"]
            ):
                raise ValueError("Different atoms or interior")
    return stock


def trials(db, d=None, pins=None):
    if d is None or pins is None:
        d, pins = plans(db)
    masses = {k: r["mass_mDa"] for k, r in drawings(d, "crossed").items()}
    for r in joined.trials(db, "crossed", ("middle",), masses, 17):
        row = json.loads(r["record_json"])
        if row["plan"] != pins["fixture"] or row["magnitude"] != grid.MIDDLE:
            raise ValueError("Incorrect load or plan")
        yield r


def points(db, trial, *, stock=None):
    if trial["study"] != "crossed" or trial["level"] != "middle" or trial["gear"] not in grid.NAMES:
        raise ValueError("Use a middle-level crossed trial")
    yield from joined.endpoints(db, trial, "service", stock)


def parents(d):
    checks = grid.parents.static(d["parent"], d["original"])
    return {n: d["original"]["bodies"][c["key"]]["levels"]["middle"] for n, c in checks.items()}


def static(d, pins, raw):
    plan = d["fixture"]
    if set(raw) != set(grid.NAMES):
        raise ValueError("Need six static results")
    result = {}
    for name, (body, pattern) in grid.SCHEDULE.items():
        row = raw[name]
        profile = plan["profiles"][name]
        layout = plan["fixtures"][pattern]
        if (row["name"], row["level"], row["plan"]) != (name, "middle", pins["fixture"]) or (
            profile["body"],
            profile["program"],
            profile["mass_mDa"],
        ) != (body, pattern, grid.MASSES[body]):
            raise ValueError("Different signed assignment")
        measured = force.evaluate(row, grid.MIDDLE, profile, layout["fields"], plan["limits"])
        result[name] = dict(
            **measured,
            mass_mDa=profile["mass_mDa"],
            extrapolated=sum(bool(q["extrapolated"]) for q in profile["estimates"].values()),
        )
    if result != d["loads"]["results"]:
        raise ValueError("Changed load or recovery scores")
    return result


def signed(grades):
    for gear, row in sorted(grades.items()):
        for axis, sign in force.AXES:
            x = row["directions"][force.key(axis, sign)]
            if x["load"] != sign * grid.MIDDLE:
                raise ValueError("Wrong direction")
            yield st.a.row(gear, "middle", axis, x["load"], force.op.layout(axis), x)


def low_groups(raw):
    """Keep the two identical drawings and rekey them by their service names."""
    selected = {}
    for program, rows in raw.items():
        word = grid.PROGRAMS[program]
        for row in rows:
            panel, j, name = row["key"]
            if name != word:
                continue
            key = panel, j, grid.CONTROL + "-" + program
            if key in selected:
                raise ValueError("Duplicate control launch")
            selected[key] = dict(key=list(key), records=row["records"])
    expected = list(grid.motion.cases(GROUPS["lower"]))
    if set(selected) != set(expected):
        raise ValueError("Incomplete control launches")
    return [selected[k] for k in expected]


def matrix(d, part, raw):
    spec = d["base"] if part == "lower" else settings(d)
    if part != "lower":
        info = d[part]
        if (
            info["recorded"] != COUNTS["launches"][part]
            or info["repeated"] != info["recorded"]
            or info["steps"] != sum(x["result"]["steps"] for r in raw for x in r["records"])
            or info["payload"] != hashlib.sha256(encode(raw).encode()).hexdigest()
        ):
            raise ValueError("Different launches")
    return grid.launches.matrix(drawings(d, part), spec, raw)


def launches(raw, hits):
    for row in flight.start_rows(raw, hits):
        yield dict(gear=row.pop("word"), **row)


def decisions(data):
    for name in sorted(data):
        pair = data[name]
        for code in range(128):
            k = flight.pilot.start(code)
            a, b = (pair[dt][k] for dt in grid.motion.PANELS)
            ok = a["ok"] and b["ok"]
            yield dict(
                gear=name,
                **flight.key_data(code),
                first=a["ok"],
                fine=b["ok"],
                passed=ok,
                lower_pN_nm=min(a["mean_torque_pN_nm"], b["mean_torque_pN_nm"]) if ok else None,
            )


def paired(db, part="crossed"):
    if part not in GROUPS:
        raise ValueError("Unknown panel")
    yield from joined.rows(db, "paired", part)


def results(db):
    """Use the small scores table alone, one row per drawing and requested service."""
    yield from joined.rows(db, "scores", "middle")


def scores_table(d, panels, grades):
    for group in ("parents", "crossed"):
        for name, shape in drawings(d, group).items():
            count = grades[group][name]["successes"]
            for drive in grid.SERVICES:
                result = grid.motion.describe(grid.motion.service(panels[group][name], drive))
                yield dict(
                    gear=name,
                    series=group,
                    sha256=shape["follower"],
                    mass_mDa=shape["mass_mDa"],
                    drive=drive,
                    static_passes=count,
                    starts=result["starts"],
                    passed=result["passing_both"],
                    qualifies=count == 8 and result["all_pass"],
                    floor_pN_nm=result["guaranteed_pN_nm"],
                    mean_with_zeros_pN_nm=result["mean_with_zeros_pN_nm"],
                )


def unpack(items, names):
    """Recover raw groups in canonical order, rejecting trailing launches."""
    it = iter(items)
    groups = []
    for step, j, k in grid.motion.cases(names):
        group = []
        for code in range(8 * j, 8 * j + 8):
            r = next(it, None)
            if (
                r is None
                or r["gear"] != k
                or r["panel"] != step
                or any(r[key] != v for key, v in flight.key_data(code).items())
            ):
                raise ValueError("Wrong launch order")
            group.append(
                dict(drive=r["motor"], start=r["start"], result=json.loads(r["result_json"]))
            )
        groups.append(dict(key=[step, j, k], records=group))
    if next(it, None) is not None:
        raise ValueError("Unexpected trailing launch")
    return groups


def reconstruct(db, d, part):
    items = list(joined.rows(db, "launches", part))
    groups = unpack(items, GROUPS[part])
    data = matrix(d, part, groups)
    if items != list(launches(groups, data)) or list(paired(db, part)) != list(decisions(data)):
        raise ValueError("Inconsistent launch or start scores")
    return data


def grade(d, data, grades):
    previous = d["parents"]["static"]
    original = grid.parents.summary(data["parents"], previous)
    crossed = grid.summary(data["crossed"])
    low = {p: data["lower"][grid.CONTROL + "-" + p] for p in grid.PROGRAMS}
    combined = scores.grade(
        data["crossed"],
        grades["crossed"],
        {k: data["parents"][k] for k in grid.NEW},
        {k: previous[k] for k in grid.NEW},
        low,
    )
    for expected, part in ((original, "parents"), (crossed, "crossed"), (combined, "summary")):
        if any(encode(d[part][k]) != encode(v) for k, v in expected.items()):
            raise ValueError(f"Different {part} scores")
    return combined


def replay(db):
    """Recompute every start, signed load and absolute mass ranking without reading state arrays."""
    d, pins = plans(db)
    raw = {t["gear"]: json.loads(t["record_json"]) for t in trials(db, d, pins)}
    grades = dict(parents=parents(d), crossed=static(d, pins, raw))
    for part, grade_rows in grades.items():
        joined.loads(db, part, signed(grade_rows))
    panels = {part: reconstruct(db, d, part) for part in GROUPS}
    if list(results(db)) != list(scores_table(d, panels, grades)):
        raise ValueError("Inconsistent service results")
    return grade(d, panels, grades)
