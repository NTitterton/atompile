"""Same launch budget and fresh held-out installations for competing physical searches."""

import math
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import endurance, game, results
from nanollm.rival import evaluation as ev

from . import designer_control as control
from . import permanent, permanent_results

SEAL = Path("reports/designer-selection.json")
OUT = Path("reports/designer-control.json")
PANELS = ("test", "refine", "endurance")
PAIRS = (
    ("online", "frozen"),
    ("online", "local"),
    ("online", "known"),
    ("frozen", "known"),
    ("known", "local"),
    ("online", "original"),
    ("online", "rule"),
    ("frozen", "original"),
    ("known", "original"),
    ("local", "original"),
)


def source(arm):
    if arm == "online":
        return control.original()
    data = control.read(control.output(arm))
    cfg = control.settings()
    spec = cfg["search"]
    expected = cfg["anchor"] if arm == "frozen" else None
    if (
        data["arm"] != arm
        or data["protocol"] != control.PIN
        or data["adapter"] != expected
        or data["launches"] != spec["launches"]
        or len(data["final"]) != spec["lanes"]
        or [r["index"] for r in data["rounds"]] != list(range(spec["rounds"]))
        or arm == "frozen"
        and data["rounds"][0]["seal"] != cfg["shared"]
    ):
        raise ValueError("Incomplete or mismatched physical search")
    return data


def candidates():
    cfg = control.settings()
    studies = {k: source(k) for k in cfg["search"]["arms"]}
    choices = {name: [game.Build(*v) for v in study["final"]] for name, study in studies.items()}
    options = game.openings()
    choices["original"] = options
    choices["rule"] = [options[cfg["selection"]["rule"]]]
    return choices, {k: fingerprint(x) for k, x in studies.items()}


def conditions(stage):
    cfg = control.settings()
    if stage not in ("validation", *PANELS):
        raise ValueError("Unknown control panel")
    validation = game.draw(cfg["selection"]["seed"], count=cfg["selection"]["count"])
    tests = game.draw(cfg["analysis"]["test"], count=game.settings()["test"]["installations"])
    old = [x for tag in (*permanent.SEARCH, "test") for x in permanent.draws(tag, [])]
    if len(set(old + validation + tests)) != len(old) + len(validation) + len(tests):
        raise ValueError("An installation was reused")
    if stage == "validation":
        return validation
    return tests[: game.settings()[stage]["installations"]]


def design(stage, groups, origin):
    cases = conditions(stage)
    if (
        len(cases) != game.settings()[stage]["installations"]
        or not groups
        or not all(groups.values())
    ):
        raise ValueError("Unexpected number of cases or empty candidate list")
    builds = list(dict.fromkeys(b for group in groups.values() for b in group))
    labels = {key: [builds.index(b) for b in parts] for key, parts in groups.items()}
    return (
        dict(
            protocol=control.PIN,
            stage=stage,
            action=stage,
            groups=labels,
            origin=origin,
            code=digest(Path(__file__)),
            evaluation=digest(Path(ev.__file__)),
            builds=[x.program for x in builds],
            installations=[x.vector for x in cases],
        ),
        builds,
        cases,
    )


def validation():
    return design("validation", *candidates())


def select(spec, rows, metadata):
    experiment, builds, cases = spec
    if (
        experiment["stage"] != "validation"
        or metadata["experiment"] != experiment
        or len(rows) != len(cases)
        or any(len(row) != len(builds) for row in rows)
    ):
        raise ValueError("Selection requires a full validation panel")
    groups = experiment["groups"]
    options = {k: [builds[i].program for i in ids] for k, ids in groups.items()}
    scores = [math.fsum(game.grade(row[i]) for row in rows) / len(rows) for i in range(len(builds))]
    grade = {k: [scores[i] for i in ids] for k, ids in groups.items()}
    return dict(
        protocol=control.PIN,
        validation=fingerprint(metadata),
        groups=options,
        physical_launches=4 * len(builds) * len(rows),
        panels=fingerprint(experiment),
        scores=grade,
        averages={k: math.fsum(values) / len(values) for k, values in grade.items()},
        winners=ev.select(options, grade),
    )


def selection(root):
    spec = validation()
    return select(spec, *ev.read(root, "validation", spec))


def locked(root, sha):
    if not sha or digest(SEAL) != sha:
        raise ValueError("Provide the published selection digest")
    doc = control.read(SEAL)
    if selection(root) != doc:
        raise ValueError("Different physical search or selection")
    return doc


def panel(stage, book):
    if stage not in PANELS:
        raise ValueError("Held-out measurements only")
    return design(
        stage, {name: [game.Build(*v)] for name, v in book["winners"].items()}, fingerprint(book)
    )


def compare(records, spec):
    settings = control.settings()["analysis"]
    header = spec["experiment"]
    groups = header["groups"]
    if len(records) != len(header["installations"]) or any(
        len(row) != len(header["builds"]) for row in records
    ):
        raise ValueError("Incomplete evaluation")
    grade = {k: results.scores([[row[i]] for row in records]) for k, (i,) in groups.items()}
    samples = results.draw(len(records), settings)
    paired = {
        a + "-" + b: permanent_results.paired_performance(
            grade[a], grade[b], samples, settings["percentiles"]
        )
        for a, b in PAIRS
    }
    return dict(
        inputs=spec["inputs"],
        plan=fingerprint(header),
        distinct=len(header["builds"]),
        launches=sum(4 * len(row) for row in records),
        steps=sum(x["steps"] for row in records for group in row for x in group),
        averages={k: results.summarize(v) for k, v in grade.items()},
        paired=paired,
    ), grade


def measure(root, sha):
    doc = locked(root, sha)
    studies = {}
    stability = {}
    for stage in PANELS:
        spec = panel(stage, doc)
        results_for_stage, scores = compare(*endurance.read(root, stage, spec))
        studies[stage] = results_for_stage
        if stage == "test":
            reference = scores
            duties = spec[2]
        else:
            if duties[: len(spec[2])] != spec[2]:
                raise ValueError("Different installation sequence")
            stability[stage] = results.consistency(reference, scores)
    return dict(
        protocol=control.PIN,
        code=digest(Path(__file__)),
        scoring=digest(Path(permanent_results.__file__)),
        metrics=digest(Path(results.__file__)),
        selection=sha,
        deployments=doc["winners"],
        panels=studies,
        stability=stability,
        search_launches=control.settings()["search"]["new_launches"],
        selection_launches=doc["physical_launches"],
        test_launches=sum(v["launches"] for v in studies.values()),
        primary=studies["test"]["paired"]["online-frozen"]["score"],
    )
