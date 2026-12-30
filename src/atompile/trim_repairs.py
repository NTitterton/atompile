"""Match surface trims to constant-mass repairs without counting a nomination twice."""

from __future__ import annotations

import hashlib
import json

from . import gear_service as reference
from . import trim_scores as scores
from . import trim_transfer as transfer

task, grid = transfer.task, scores.grid
joined, st, encode = reference.joined, reference.st, reference.encode

NAME = "trim-repairs"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    base="rules-five-loads",
    parent="rules-service-motion",
    rules="rules-trim-service",
    edits="rules-trim-exchange",
    original="service-loads",
    calibration="service-loads-plan",
    plan="trim-service-plan",
    menu="trim-exchange-plan",
    picks="trim-exchange-choices",
    loads="trim-loads",
    repairs="trim-exchange",
    parents="service-motion",
    drives="trim-drive",
    summary="trim-service",
)
LOCKS = dict(
    rules="11507cf1203d01e5d7348cbb0a480953fdb85edf8a3e6a2f87b87e8ca355279d",
    edits=task.RULES,
    plan="88dcc6b06977293f8992cd0e4f0cb9f1a8f552e2c0a4f9405dde7455b87c7c30",
    menu="f600ecf4ed34fc396be7196b477521fb068d3beded266f5b68d917495e85906e",
    picks="a02eb501936f90c77a5afaec9e3cdbcd5eeb39f30492db9ad2eec0551ea4c6e7",
)
PARTS = {"trims": len(grid.NAMES), "repairs": 7}


def counts(n):
    """The size of the drive panel depends on the ties in the signed tests."""
    if type(n) is not int or not len(grid.FIXED) <= n <= len(grid.NAMES):
        raise ValueError("Impossible motion selection")
    return dict(
        plans=dict(settings=len(PLANS)),
        rotors=dict(geometry=1 + sum(PARTS.values())),
        options=dict(offers=sum(v[0] for v in task.LEGAL.values())),
        decisions=dict(selected=len(task.PARENTS) * len(task.METHODS)),
        trials=dict(PARTS),
        loads={k: v * 8 for k, v in PARTS.items()},
        compliance=dict(middle=sum(PARTS.values())),
        launches=dict(trims=n * 256),
        paired=dict(trims=n * 128),
        scores=dict(middle=n * len(grid.SERVICES)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Trim Repairs manifest")
    db = joined.Snapshot(root, sha256=sha256)
    c = dict(db.counts)
    states = c.pop("states", {})
    n = c.get("launches", {}).get("trims", 0)
    if (
        type(n) is not int
        or c != counts(n // 256)
        or set(states) != set(PARTS)
        or any(type(v) is not int or not 0 < v <= 17 * PARTS[k] for k, v in states.items())
    ):
        raise ValueError("Wrong trial or state inventory")
    return db


def settings(d):
    return grid.settings(d["rules"], d["base"], d["parent"])


def selected(d):
    return transfer.resolve(d["picks"]["choices"])


def check(d, pins, *, partial=False):
    if any(pins[k] != v for k, v in LOCKS.items()):
        raise ValueError("Changed frozen assignments")
    settings(d)
    panel = d["plan"]
    choices = d["picks"]
    task.inventory(d["edits"], panel, d["menu"])
    proposed = task.picks(d["menu"], choices["policies"], d["calibration"]["calibration"])
    for key in ("base", "parent", "original", "calibration", "rules", "plan"):
        path = PLANS[key]
        source = (
            "configs/" + path.removeprefix("rules-")
            if path.startswith("rules-")
            else "reports/" + path
        ) + ".json"
        for owner in ("rules", "edits"):
            if d[owner]["sources"].get(source, pins[key]) != pins[key]:
                raise ValueError("Changed source")
    if (
        panel["rules"] != pins["rules"]
        or tuple(sorted(panel["drawings"])) != grid.NAMES
        or choices["plan"] != pins["menu"]
        or choices["protocol"] != pins["edits"]
        or encode(proposed) != encode(choices["choices"])
        or len(selected(d)) != PARTS["repairs"]
        or panel["controls"]["parents"] != grid.parents.static(d["parent"], d["original"])
    ):
        raise ValueError("Different choices or controls")
    if partial:
        return
    report, repair = d["summary"], d["repairs"]
    names = d["loads"]["decision"]["drive"]
    drives, parents = d["drives"], d["parents"]
    if (
        set(repair["drawings"]) != set(selected(d))
        or repair["rules"] != pins["edits"]
        or repair["picks"] != pins["picks"]
        or repair["parent_report"] != pins["loads"]
        or any(d[k]["plan"] != pins["plan"] for k in ("loads", "repairs", "drives", "summary"))
        or any(d[k]["rules"] != pins["rules"] for k in ("loads", "drives", "summary"))
        or any(
            d[k]["nominal_pN_nm"] != grid.MIDDLE for k in ("loads", "repairs", "drives", "parents")
        )
        or report["sources"]
        != {"reports/" + PLANS[k] + ".json": pins[k] for k in ("parents", "drives", "loads")}
        or drives["static"] != pins["loads"]
        or parents["rules"] != pins["parent"]
        or parents["static"] != panel["controls"]["parents"]
        or not parents["positions"] == drives["positions"] == panel["positions"]
        or not parents["kernels"] == drives["kernels"] == panel["driver_kernels"]
        or panel["common_teeth"] != parents["common_teeth"]
        or names != report["selected"]
        or names != sorted(set(names))
        or not set(grid.FIXED) <= set(names) <= set(grid.NAMES)
        or drives["drawings"] != {k: panel["drawings"][k] for k in names}
    ):
        raise ValueError("Changed brake, fixture or receipts")
    for key, (parent, i, uid) in selected(d).items():
        row = repair["drawings"][key]
        original = panel["drawings"][parent]
        removed = task.game.edit(d["menu"]["cases"][parent]["row"], i, original["removed"])
        if (
            (row["parent"], row["move"], row["carbon_sha256"]) != (parent, i, uid)
            or row["removed"] != removed
            or any(
                row[k] != original[k]
                for k in ("mass_mDa", "follower_atoms", "driver", "diameters_A", "envelope_A")
            )
        ):
            raise ValueError("Changed repair or moving mass")


def plans(db):
    d, pins = joined.documents(db, PLANS)
    check(d, pins)
    return d, pins


def drawings(d, part):
    if part not in PARTS:
        raise ValueError("Choose trims or repairs")
    return d["plan" if part == "trims" else "repairs"]["drawings"]


def inventory(db, d=None):
    if d is None:
        d, _ = plans(db)
    stock = st.inventory(db)
    if set(stock) != {"S8", *grid.NAMES, *selected(d)}:
        raise ValueError("Unexpected gear inventory")
    driver = reference.flight.signature(stock["S8"])
    seen = set()
    for part in PARTS:
        for k, row in drawings(d, part).items():
            rotor = stock[k]
            if (
                rotor["pair_mDa"] != row["mass_mDa"]
                or len(rotor["atomic_numbers"]) != row["follower_atoms"]
                or row["driver"] != driver
                or reference.flight.signature(rotor) != row["follower"]
                or row["follower"] in seen
                or grid.e.stamp(row["removed"]) != row["carbon_sha256"]
            ):
                raise ValueError("Different atom order, mass or identity")
            seen.add(row["follower"])
    return stock


def trials(db, part="trims", *, validated=None):
    d, pins = plans(db) if validated is None else validated
    weights = {k: r["mass_mDa"] for k, r in drawings(d, part).items()}
    for trial in joined.trials(db, part, ("middle",), weights, 17):
        row = json.loads(trial["record_json"])
        if (
            row["plan"] != pins["plan" if part == "trims" else "picks"]
            or row["magnitude"] != grid.MIDDLE
        ):
            raise ValueError("Wrong plan or load")
        yield trial


def points(db, trial, *, stock=None):
    if trial["study"] not in PARTS or trial["level"] != "middle":
        raise ValueError("Use a Trim Repairs trial")
    yield from joined.endpoints(db, trial, "service", stock)


def options(d):
    """Retain all candidates and mark exactly which have a physical measurement."""
    for parent in task.PARENTS:
        votes = d["picks"]["choices"][parent]
        case = d["menu"]["cases"][parent]
        for i, entry in enumerate(case["children"]):
            a, b = task.game.exchange(case["row"], i)
            methods = [k for k in task.METHODS if votes["moves"][k] == i]
            yield dict(
                parent=parent,
                move=i,
                remove=list(a),
                fill=list(b),
                carbon_sha256=entry["carbon_sha256"],
                estimate_ppm=votes["net_ppm"][i],
                forecast_mdeg=votes["forecast_mdeg"][i],
                methods=methods,
                measured=transfer.key(parent, i) if methods else None,
            )


def offers(db):
    yield from joined.rows(db, "options", "offers")


def nominations(db):
    yield from joined.rows(db, "decisions", "selected")


def compliance(db):
    yield from joined.rows(db, "compliance", "middle")


def results(db):
    """Drive scores cover selected trims only. The seven repairs have no launch data."""
    yield from joined.rows(db, "scores", "middle")


def assignments(d, part):
    if part == "trims":
        return d["plan"]["profiles"]
    if part != "repairs":
        raise ValueError("Unknown trial group")
    results = {}
    calibration = d["calibration"]["calibration"]
    for name, (parent, i, _) in selected(d).items():
        prior = d["plan"]["profiles"][parent]
        k = d["menu"]["cases"][parent]["children"][i]["k_A2"]
        predictions = prior["estimates"] if k is None else task.profile(k, calibration)
        results[name] = dict(mass_mDa=prior["mass_mDa"], fallback=k is None, estimates=predictions)
    return results


def static(d, pins, part, raw):
    profiles = assignments(d, part)
    if set(profiles) != set(raw):
        raise ValueError("Missing signed tests")
    plan = d["plan"]
    hits = {}
    for name, profile in profiles.items():
        row = raw[name]
        if row["plan"] != pins["plan" if part == "trims" else "picks"] or (
            row["name"],
            row["level"],
        ) != (name, "middle"):
            raise ValueError("Different drawing or experiment")
        value = reference.force.evaluate(row, grid.MIDDLE, profile, plan["fields"], plan["limits"])
        extra = (
            dict(fallback=profile["fallback"])
            if part == "repairs"
            else dict(
                extrapolated=sum(bool(x["extrapolated"]) for x in profile["estimates"].values())
            )
        )
        hits[name] = dict(**value, mass_mDa=profile["mass_mDa"], **extra)
    receipt = d["loads" if part == "trims" else "repairs"]
    if encode(hits) != encode(receipt["results"]):
        raise ValueError("Changed signed grades")
    return hits


def decide(d, hits):
    trim = grid.grade(d["plan"]["profiles"], d["plan"]["controls"], hits["trims"])
    repair = transfer.grade(d["picks"]["choices"], hits["trims"], hits["repairs"])
    if trim != d["loads"]["decision"] or repair != d["repairs"]["decision"]:
        raise ValueError("Changed selection or repair")
    return trim, repair


def compliance_rows(hits, selected_for_motion):
    for part in PARTS:
        for name, r in sorted(hits[part].items()):
            yield dict(
                gear=name,
                series=part,
                mass_mDa=r["mass_mDa"],
                signed=r["successes"],
                resolved=r["valid"],
                returned=r["returned"],
                passed=r["passed"],
                predicted=r["predicted"] if not r.get("fallback") else None,
                margin_mdeg=r["margin_mdeg"],
                motion=name in selected_for_motion,
            )


def decision_rows(repair):
    for parent in task.PARENTS:
        state = repair["drawings"][parent]
        for method in task.METHODS:
            m = state["methods"][method]
            yield dict(
                parent=parent,
                method=method,
                gear=m["id"],
                move=m["move"],
                mass_mDa=state["mass_mDa"],
                before=state["parent"]["successes"],
                after=m["successes"],
                returned=m["returned"],
                gained=m["gained"],
                lost=m["lost"],
                repaired=m["repaired"],
                damaged=m["damaged"],
            )


def matrix(d, groups):
    receipt = d["drives"]
    if (
        receipt["payload"] != hashlib.sha256(encode(groups).encode()).hexdigest()
        or receipt["steps"] != sum(e["result"]["steps"] for r in groups for e in r["records"])
        or receipt["recorded"] != len(receipt["drawings"]) * 256
        or receipt["repeated"] != receipt["recorded"]
    ):
        raise ValueError("Changed motion observations")
    drive = grid.launches.matrix(receipt["drawings"], settings(d), groups)
    if encode({k: scores.services(v) for k, v in drive.items()}) != encode(receipt["results"]):
        raise ValueError("Changed drive score")
    return drive


def score_rows(d, hits, drive):
    for key in sorted(drive):
        x = d["drives"]["drawings"][key]
        passes = hits["trims"][key]["successes"]
        row = scores.comparisons.row(x["mass_mDa"], passes, scores.services(drive[key]))
        if row != d["summary"]["drawings"][key]:
            raise ValueError("Changed joint result")
        for service in grid.SERVICES:
            q = row["services"][service]
            yield dict(
                gear=key,
                series="trims",
                sha256=x["follower"],
                mass_mDa=x["mass_mDa"],
                drive=service,
                static_passes=passes,
                starts=q["starts"],
                passed=q["passes"],
                qualifies=q["qualifies"],
                floor_pN_nm=q["guaranteed_pN_nm"],
                mean_with_zeros_pN_nm=q["mean_with_zeros_pN_nm"],
            )


def inspect(db):
    d, pins = plans(db)
    if db.counts["launches"]["trims"] != d["drives"]["recorded"]:
        raise ValueError("Wrong number of selected trims")
    hits = {}
    for part in PARTS:
        raw = {
            r["gear"]: json.loads(r["record_json"]) for r in trials(db, part, validated=(d, pins))
        }
        hits[part] = static(d, pins, part, raw)
        joined.loads(db, part, reference.signed(hits[part]))
    trim, repair = decide(d, hits)
    readings = list(joined.rows(db, "launches", "trims"))
    drive = trim["drive"]
    groups = reference.unpack(readings, drive)
    result = matrix(d, groups)
    rows = list(score_rows(d, hits, result))
    for actual, expected in (
        (offers(db), options(d)),
        (compliance(db), compliance_rows(hits, drive)),
        (nominations(db), decision_rows(repair)),
        (readings, reference.launches(groups, result)),
        (joined.rows(db, "paired", "trims"), reference.decisions(result)),
        (results(db), rows),
    ):
        if list(actual) != list(expected):
            raise ValueError("Different decisions or scores")
    return d, pins, result, dict(static=trim, exchange=repair, drive=rows)


def replay(db):
    """Recheck every signed test, nomination and drive grade without reading coordinates."""
    return inspect(db)[3]


def joint(db, original):
    """Recompute pooled rankings using Gear Service for the twelve controls."""
    d, pins, drive, _ = inspect(db)
    baseline, hashes = reference.plans(original)
    if any(pins[k] != hashes[k] for k in ("base", "parent", "original", "parents")):
        raise ValueError("Different Gear Service parent records")
    other = reference.reconstruct(original, baseline, "parents")
    result = scores.grade(d["plan"], d["loads"], other, drive)
    if any(encode(d["summary"][k]) != encode(v) for k, v in result.items()):
        raise ValueError("Different pooled budget comparison")
    return result
