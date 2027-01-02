"""Translate every shuffled answer and inspector choice back to the gear."""

from __future__ import annotations

from pathlib import Path

from . import brake_choices as baseline
from . import paired_queries as paired
from . import shuffled_cuts as study
from .fetch import digest

p, d = study.p, study.d
LIMIT = 10_000_000
N = study.M
SIZE = 240
BLOCKS = 6
REPORT = study.PRED
RAW = study.RAW
VERSION = "shuffled-choices-1"
TEAMS = ("base", *(arm + "-" + label for arm in study.ARMS for label in p.STAGES))


def key(name, arm):
    if arm not in study.ARMS or name not in p.names():
        raise ValueError("Unknown player")
    return name if name == "base" else name + "-" + arm


PLAYERS = ("base", *(key(name, arm) for name in p.names()[1:] for arm in study.ARMS))
READOUTS = len(PLAYERS) * paired.WIDTH * SIZE * BLOCKS


def validate(model, ticket):
    links = study.settings()["sources"]
    earlier = d.read(p.FIT, links[str(p.FIT)])
    plan = model["plan"]
    if (
        model["version"] != study.VERSION
        or plan["reference"] != links[str(p.FIT)]
        or plan["protocol"] != study.PIN
        or plan["view"] != "shuffled"
        or model["rows"] != 80640
        or model["steps"] != 5040
        or model["adapters"] != 18
        or set(plan) != set(earlier["plan"]) | {"view", "reference", "questions", "payoffs"}
        or any(
            earlier["plan"][k] != plan[k]
            for k in earlier["plan"]
            if k not in ("source", "protocol", "prompts")
        )
        or not plan["source"]
        or not d.fingerprint(plan["prompts"])
        or d.stamp(ticket) != plan["prompts"]
        or plan["payoffs"] != ticket["payoffs"]
        or ticket["protocol"] != study.PIN
        or ticket["plan"] != plan["questions"]
        or ticket["training"] != plan["inputs"]
        or ticket["tokenizer"] != plan["tokenizer"]
        or ticket["tokens"] != 1263360
        or ticket["rows"] != 3360
        or ticket["markers"] != 53760
        or not 0 <= model["physical_error"] <= 2e-10
        or not 0 <= model["physical_gradient_error"] <= 2e-9
    ):
        raise ValueError("Wrong training comparison")
    rows = study.fresh(plan["questions"])
    groups = ticket["groups"]["test"]
    if set(groups) != {str(k) for k in range(BLOCKS)}:
        raise ValueError("Incomplete test groups")
    ordered = [groups[str(i)] for i in range(BLOCKS)]
    if len({k["tokens"]["inputs"] for k in ordered}) != BLOCKS:
        raise ValueError("Reused test inputs")
    for i, group in enumerate(ordered):
        view = study.VIEWS[i // 2]
        section = p.sections("test")[i % 2]
        if (
            group["mode"] != "test"
            or group["index"] != i
            or group["part"] != i % 2
            or group["shuffle"] != study.PIN
            or group["view"] != view
            or group["drafts"] != d.stamp(rows[section])
            or group["maps"] != d.stamp(study.orders("test", view)[section])
            or group["tokenizer"] != plan["tokenizer"]
            or group["tokens"]["rows"] != SIZE
            or group["tokens"]["queries"] != 16
        ):
            raise ValueError("Test mappings, tokenizer or group changed")
    return ordered, earlier


def fitted(pin):
    trained = d.read(study.FIT, pin)
    ticket = d.read(study.TOKENS, trained["plan"]["prompts"])
    panels, old = validate(trained, ticket)
    return panels, {"original": old, "mixed": trained}


def expected(arms):
    weights = {
        key(f"{role}-{stage}-{seed}", arm): arms[arm]["run"]["seeds"][str(seed)][stage]["adapters"][
            role
        ]
        for role, stage, seed in baseline.MODELS
        for arm in study.ARMS
    }
    if (
        set(weights) != set(PLAYERS[1:])
        or len(set(weights.values())) != 36
        or not all(map(d.fingerprint, weights.values()))
    ):
        raise ValueError("Incomplete pair of adapter sets")
    return weights


def decide(values):
    if set(values) != set(PLAYERS) or any(
        v.shape != (N * 3, paired.WIDTH) for v in values.values()
    ):
        raise ValueError("Different score panel")
    answers = {}
    for i, view in enumerate(study.VIEWS):
        section = slice(i * N, (i + 1) * N)
        maps = study.orders("test", view)
        roles = {k: {} for k in p.ROLES}
        for arm in study.ARMS:
            logits = {k: values[key(k, arm)][section] for k in p.names()}
            groups = baseline.forecasts(logits)
            for r, role in enumerate(p.ROLES):
                for label in ("base", *p.STAGES):
                    team = label if label == "base" else arm + "-" + label
                    policies = groups["designer" if label == "base" else role][label]
                    winners = [
                        m[r][baseline.winner(z)] for m, z in zip(maps, policies, strict=True)
                    ]
                    if roles[role].setdefault(team, winners) != winners:
                        raise ValueError("Wrong shared base")
        answers[view] = roles
    return answers


def receipt(job, groups, raw, checks, archive):
    panels, arms = fitted(job["fit"])
    if (
        job["protocol"] != study.PIN
        or job["source"] != digest(Path(__file__))
        or job["weights"] != expected(arms)
        or job["tokens"] != arms["mixed"]["plan"]["prompts"]
        or panels != groups
        or not d.fingerprint(archive)
    ):
        raise ValueError("Different shuffle measurement")
    values = paired.verify(job, groups, PLAYERS, raw, checks)
    return dict(
        version=VERSION,
        job=job,
        checks=checks,
        choices=decide(values),
        raw=archive,
        readouts=READOUTS,
        questions=N,
        plan=arms["mixed"]["plan"]["questions"],
    )


def locked(pin):
    doc = d.read(REPORT, pin)
    raw = d.read(RAW, doc["raw"], LIMIT, packed=True)
    job = doc["job"]
    expected_doc = receipt(job, fitted(job["fit"])[0], raw, doc["checks"], doc["raw"])
    if d.encode(doc) != d.encode(expected_doc):
        raise ValueError("Different physical answer or readout record")
    return doc
