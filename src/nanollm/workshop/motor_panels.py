"""Common installations for selecting fixed machines and testing single repairs."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import evaluation as ev
from nanollm.rival import game, league, results

from . import cache, control_panels
from . import constant_results as scoring
from . import motor_game as g
from . import motor_play as play

ROOT = g.ROOT / "panels"
SEAL = Path("reports/motor-selection.json")
REPORT = Path("reports/motor-comparison.json")


def sources():
    cfg = g.settings()
    spec = cfg["search"]
    records = {arm: play.read(g.report(arm)) for arm in g.ARMS}
    for arm, row in records.items():
        if (
            row["arm"] != arm
            or row["protocol"] != g.PIN
            or row["launches"] != spec["launches"]
            or len(row["final"]) != spec["lanes"]
            or [s["index"] for s in row["rounds"]] != list(range(spec["rounds"]))
            or any((s["designer"] is not None) != (arm == "motor") for s in row["rounds"])
        ):
            raise ValueError("Changed motor search")
    if (
        records["frozen"]["adapter"] != cfg["anchor"]
        or records["known"]["adapter"] is not None
        or records["motor"]["adapter"] in (None, cfg["anchor"])
        or records["motor"]["rounds"][0]["seal"] != records["frozen"]["rounds"][0]["seal"]
        or sum(r["new_launches"] for r in records.values()) != spec["new_launches"]
    ):
        raise ValueError("Inconsistent starting point or physical budget")
    records["speed"] = play.control.original()
    return records


def candidates():
    studies = sources()
    options = {name: [game.Build(*v) for v in entry["final"]] for name, entry in studies.items()}
    options["openings"] = game.openings()
    for name, program in g.motor.settings()["choices"].items():
        options[name] = [game.Build(*program)]
    order = g.settings()["selection"]["groups"]
    if set(options) != set(order):
        raise ValueError("Incomplete validation tournament")
    return {k: options[k] for k in order}, {k: fingerprint(v) for k, v in studies.items()}


@lru_cache(maxsize=1)
def independent():
    cfg = g.settings()
    selection, analysis, live = cfg["selection"], cfg["analysis"], cfg["deployment"]
    validation = game.draw(selection["seed"], count=selection["count"])
    tests = game.draw(analysis["test"], count=analysis["panels"]["test"][0])
    sessions = game.draw(live["draw"], count=live["requests"])
    new = validation + tests + sessions
    existing = {x for stage in ("validation", "test") for x in control_panels.conditions(stage)}
    existing.update(g.motor.plan("test")[2])
    search = cfg["search"]
    for step in range(search["rounds"]):
        for lane in range(search["lanes"]):
            existing.update(game.draw(search["seed"], 0, step, lane, count=search["offers"]))
    if len(set(new)) != len(new) or existing.intersection(new):
        raise ValueError("Another installation was used for training, selection or testing")
    return {"validation": tuple(validation), "test": tuple(tests), "live": tuple(sessions)}


def conditions(stage):
    source = independent()
    if stage in source:
        return list(source[stage])
    if stage not in g.PANELS:
        raise ValueError("No motor panel for this stage")
    return list(source["test"][: g.settings()["analysis"]["panels"][stage][0]])


def unique(options):
    """Do not count the same installation on the same machine twice in a panel."""
    if not options or not all(options.values()):
        raise ValueError("Empty candidate set")
    builds = list(dict.fromkeys(b for values in options.values() for b in values))
    maps = {k: [builds.index(b) for b in values] for k, values in options.items()}
    return dict(builds=[b.program for b in builds], groups=maps)


def schedule(stage, draws, source):
    cases = conditions(stage)
    mode = g.mode("test" if stage == "live" else stage)
    if len(draws) != len(cases):
        raise ValueError("A deployment is missing")
    return dict(
        protocol=g.PIN,
        code=digest(Path(__file__)),
        game=digest(Path(g.__file__)),
        simulator=g.motor.sources(),
        source=source,
        stage=stage,
        mode=mode,
        cases=[
            dict(installation=s.vector, **unique(options))
            for s, options in zip(cases, draws, strict=True)
        ],
    )


def validation():
    options, source = candidates()
    return schedule("validation", [options] * len(conditions("validation")), source)


def panel(stage, doc):
    if stage not in g.PANELS or doc["protocol"] != g.PIN:
        raise ValueError("Unknown installation panel or choices")
    options = {k: [game.Build(*doc["winners"][k])] for k in g.settings()["selection"]["groups"]}
    return schedule(stage, [options] * len(conditions(stage)), fingerprint(doc))


def validate(row, key, i, case, spec, *, contacts=False):
    if row["plan"] != key or row["index"] != i or row["case"] != case:
        raise ValueError("Wrong machine or paired installation")
    builds = [game.Build(*v) for v in case["builds"]]
    stress = game.Installation(*case["installation"])
    return g.verify(row["measurements"], builds, [stress] * len(builds), spec, contacts=contacts)


def collect(root, plan, *, pool=None, reserve=10, stop=None, contacts=False, emit=None):
    """Generate missing installations or validate them without a model or optimizer."""
    key = fingerprint(plan)
    folder = root / plan["stage"]
    n = len(plan["cases"])
    limit = n if stop is None else stop
    if type(limit) is not int or not 1 <= limit <= n or not 1 <= reserve <= 100000:
        raise ValueError("Unexpected panel length or reserve")
    with league.lock(folder, verify=pool is None):
        host = g.motor.host() if pool is not None else None
        samples = steps = physical = 0
        trials = []
        hashes = []
        for i, case in enumerate(plan["cases"][:limit]):
            path = ev.record_path(folder, i)
            new = not path.exists()
            if new:
                if pool is None:
                    raise ValueError("Missing motor launches")
                cache.budget(folder, reserve, 64_000_000)
                builds = [game.Build(*p) for p in case["builds"]]
                stress = game.Installation(*case["installation"])
                data = g.measure(pool, builds, [stress] * len(builds), plan["mode"])
                row = dict(plan=key, index=i, case=case, host=host, measurements=data)
            else:
                row = league.restore(path)
                if host is None:
                    host = row["host"]
                    league.consistent(host["launch"])
                if row["host"] != host:
                    raise ValueError("Different implementations within panel")
            verified = validate(row, key, i, case, plan["mode"], contacts=contacts)
            if new:
                league.store(path, row)
                print(plan["stage"], i + 1, "of", limit, 4 * len(verified), "launches", flush=True)
            hashes.append(digest(path))
            samples += sum(len(z["motion"]) for group in row["measurements"] for z in group)
            steps += sum(z["steps"] for group in verified for z in group)
            physical += len(verified) * 4
            trials.append(verified)
            if emit is not None:
                emit(i, row)
        if n != limit:
            return None
        if len(list(folder.glob("installation-*.json.gz"))) != n:
            raise ValueError("Unexpected additional launches")
        stamp = dict(
            plan=key,
            receipts=fingerprint(hashes),
            host=host,
            launches=physical,
            steps=steps,
            samples=samples,
        )
        return stamp, trials


def select(plan, stamp, trials):
    cases = plan["cases"]
    spec = g.settings()["selection"]
    if (
        plan["stage"] != "validation"
        or fingerprint(plan) != stamp["plan"]
        or len(trials) != spec["count"]
        or len(cases) != len(trials)
        or list(cases[0]["groups"]) != spec["groups"]
        or any(row[k] != cases[0][k] for row in cases for k in ("groups", "builds"))
        or any(len(row) != len(cases[0]["builds"]) for row in trials)
    ):
        raise ValueError("Incomplete validation panel")
    grades = [
        math.fsum(game.grade(trial) for trial in group) / len(trials)
        for group in zip(*trials, strict=True)
    ]
    groups = cases[0]["groups"]
    options = {k: [cases[0]["builds"][i] for i in ids] for k, ids in groups.items()}
    scores = {k: [grades[i] for i in ids] for k, ids in groups.items()}
    return dict(
        protocol=g.PIN,
        source=plan["source"],
        validation=stamp,
        groups=options,
        scores=scores,
        averages={k: math.fsum(v) / len(v) for k, v in scores.items()},
        winners=ev.select(options, scores),
    )


def selection(root):
    plan = validation()
    return select(plan, *collect(root, plan))


def locked(root, sha):
    if not sha or digest(SEAL) != sha:
        raise ValueError("Expected the published motor selection digest")
    book = play.read(SEAL)
    if selection(root) != book:
        raise ValueError("Different terminal designs or validation results")
    return book


def describe(rows):
    """Distinguish a fast motor, high brake work and a mechanically acceptable run."""
    z = scoring.scores(rows)
    z["score"] = np.asarray([game.grade(row) for row in rows])[:, None]
    flat = [r for row in rows for r in row]
    successes = [r for r in flat if r["admissible"]]
    done = [r for r in flat if r["status"] == "completed"]

    def speed(group):
        return (
            None
            if not group
            else dict(
                signed_travel=math.fsum(v["throughput"] for v in group) / len(group),
                late=math.fsum(v["late_throughput"] for v in group) / len(group),
                work_vs_ideal=math.fsum(v["work_vs_ideal"] for v in group) / len(group),
            )
        )

    info = dict(
        passes=len(successes),
        complete=int(z["complete"].sum()),
        by_start=dict(zip(g.SLOTS, z["pass_rate"].sum(0).tolist(), strict=True)),
        failures=dict(Counter(k for row in flat for k in row["failures"])),
        status=dict(Counter(row["status"] for row in flat)),
        first_faults=dict(Counter(str(g.fault(row)) for row in flat)),
        below_tenth=sum(v["throughput"] < 0.1 for v in done),
        completed=speed(done),
        successful=speed(successes),
        credit=float(z["credit"].mean()),
        score=float(z["score"].mean()),
    )
    return info, z


def compare(plan, stamp, rows, take, *, base="motor", checks=None):
    groups = plan["cases"][0]["groups"]
    if (
        stamp["plan"] != fingerprint(plan)
        or len(plan["cases"]) != len(rows)
        or len(rows) != take.shape[1]
        or any(
            set(v["groups"]) != set(groups)
            or any(len(ids) != 1 for ids in v["groups"].values())
            or len(v["builds"]) != len(r)
            for v, r in zip(plan["cases"], rows, strict=True)
        )
    ):
        raise ValueError("Each entry must have a single paired result per installation")
    statistics = {}
    raw = {}
    for name in groups:
        trials = [
            row[spec["groups"][name][0]] for spec, row in zip(plan["cases"], rows, strict=True)
        ]
        statistics[name], raw[name] = describe(trials)
    contrasts = {}
    pct = g.settings()["analysis"]["percentiles"]
    pairs = [(base, k) for k in groups if k != base]
    for a, b in pairs + list(checks or []):
        left, right = raw[a], raw[b]
        changes = {
            k: scoring.paired(left[k], right[k], take, pct)
            for k in ("score", "complete", "pass_rate", "credit")
        }
        contrasts[f"{a}-{b}"] = dict(
            **changes,
            common=scoring.common(left, right, take, pct),
            individual=scoring.transition(right["pass_rate"], left["pass_rate"]),
            together=scoring.transition(right["complete"], left["complete"]),
        )
    return dict(**stamp, installations=len(rows), arms=statistics, paired=contrasts), raw


def measure(root, sha):
    book = locked(root, sha)
    settings = g.settings()
    panels = {}
    stability = {}
    checks = [
        ("speed", "trained"),
        ("frozen", "known"),
        ("known", "openings"),
        ("trained", "original"),
    ]
    for stage in g.PANELS:
        spec = panel(stage, book)
        take = results.draw(len(spec["cases"]), settings["analysis"])
        panels[stage], raw = compare(spec, *collect(root, spec), take, checks=checks)
        info = {
            name: dict(ok=s["pass_rate"][:, None, :], credit=s["credit"][:, None, :])
            for name, s in raw.items()
        }
        if stage == "test":
            reference = info
        else:
            stability[stage] = results.consistency(reference, info)
    return dict(
        protocol=g.PIN,
        code=digest(Path(__file__)),
        scoring=digest(Path(scoring.__file__)),
        metrics=digest(Path(results.__file__)),
        selection=sha,
        deployments=book["winners"],
        panels=panels,
        stability=stability,
        training_launches=settings["search"]["new_launches"],
        validation_launches=book["validation"]["launches"],
        test_launches=sum(v["launches"] for v in panels.values()),
        primary=panels["test"]["paired"]["motor-speed"]["score"],
    )
