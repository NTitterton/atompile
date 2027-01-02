"""Recover physical choices and quantify whole-marker reversal effects."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import brake_choices as baseline
from . import paired_queries as paired
from . import separate_cuts as study
from .fetch import digest

p, d = study.p, study.d
LIMIT = 10_000_000
N = study.M
SIZE = 240
BLOCKS = 8
REPORT = study.PRED
RAW = study.RAW
VERSION = "separate-choices-1"
TEAMS = ("base", *p.STAGES)
PLAYERS = p.names()
READOUTS = BLOCKS * SIZE * len(PLAYERS) * paired.WIDTH


def validate(model, ticket, probe):
    cfg = study.settings()["sources"]
    old = d.read(study.original.FIT, cfg[str(study.original.FIT)])
    study.validate_tokens(ticket)
    plan = model["plan"]
    if (
        model["version"] != "separate-fit-1"
        or plan["protocol"] != study.PIN
        or plan["comparison"] != cfg[str(study.original.FIT)]
        or d.stamp(ticket) != plan["prompts"]
        or set(plan) != set(old["plan"]) | {"probe", "comparison"}
        or any(
            plan[k] != v
            for k, v in old["plan"].items()
            if k not in ("source", "protocol", "prompts")
        )
        or not plan["source"]
        or plan["payoffs"] != ticket["payoffs"]
        or d.stamp(probe) != plan["probe"]
        or model["rows"] != 80640
        or model["steps"] != 5040
        or model["adapters"] != 18
        or not 0 <= model["physical_error"] <= 2e-10
        or not 0 <= model["physical_gradient_error"] <= 2e-9
    ):
        raise ValueError("Changed training plan or study mask")
    study.validate_probe(probe, ticket, plan["prompts"])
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
            or group["shuffle"] != study.original.PIN
            or group["view"] != view
            or group["drafts"] != d.stamp(rows[section])
            or group["maps"] != d.stamp(study.orders("test", view)[section])
            or group["tokenizer"] != plan["tokenizer"]
            or group["tokens"]["rows"] != SIZE
            or group["tokens"]["queries"] != 16
        ):
            raise ValueError("Test mappings, tokenizer or group changed")
    return ordered


def fitted(pin):
    trained = d.read(study.FIT, pin)
    ticket = d.read(study.TOKENS, trained["plan"]["prompts"])
    probe = d.read(study.PROBE, trained["plan"]["probe"])
    return validate(trained, ticket, probe), trained


def expected(model):
    weights = {
        f"{role}-{stage}-{seed}": model["run"]["seeds"][str(seed)][stage]["adapters"][role]
        for role, stage, seed in baseline.MODELS
    }
    if (
        set(weights) != set(PLAYERS[1:])
        or len(set(weights.values())) != 18
        or not all(map(d.fingerprint, weights.values()))
    ):
        raise ValueError("Missing player or repeated weights")
    return weights


def reverse_scores(values):
    """Compare raw scores at physical markers in the two intact orders."""
    check = {}
    for k in PLAYERS:
        a = values[k].reshape(4, N, p.COLS, 2)
        x, y = a[1], a[3, :, ::-1]
        delta = study.differences(x, y)
        bits = x.view(np.uint32) != y.view(np.uint32)
        check[k] = dict(
            **delta, bit_changes=int(bits.sum()), drawings=int(bits.any(axis=(1, 2)).sum())
        )
    return dict(
        scores=sum(v["scores"] for v in check.values()),
        changed=sum(v["changed"] for v in check.values()),
        bit_changes=sum(v["bit_changes"] for v in check.values()),
        maximum=max(v["maximum"] for v in check.values()),
        players=check,
    )


def resolutions(a, b, first, second):
    """Separate changes on exact ties from changed relative probabilities."""
    if not len(a) or len(a) != len(first) or len(a) != len(b) or len(b) != len(second):
        raise ValueError("Expected paired signatures")
    changed = equal = ties = only = 0
    for x, y, u, v in zip(a, b, first, second, strict=True):
        same = x == y[::-1]
        tied = x.count(max(x)) > 1
        equal += same
        ties += tied
        if u != v:
            changed += 1
            if same:
                if not tied:
                    raise ValueError("Mapped to a different option without a tie")
                only += 1
    return dict(
        changed=changed, identical=equal, ties=ties, tie_only=only, other_changes=changed - only
    )


def decide(values):
    if set(values) != set(PLAYERS) or any(
        v.shape != (4 * N, paired.WIDTH) for v in values.values()
    ):
        raise ValueError("Different score ledger")
    answers = {}
    records = {}
    for i, view in enumerate(study.VIEWS):
        part = slice(i * N, (i + 1) * N)
        maps = study.orders("test", view)
        forecast = baseline.forecasts({k: v[part] for k, v in values.items()})
        chosen, rounded = {}, {}
        for r, role in enumerate(p.ROLES):
            chosen[role] = {}
            rounded[role] = {}
            for key in TEAMS:
                z = forecast["designer" if key == "base" else role][key]
                rounded[role][key] = z
                chosen[role][key] = [a[r][baseline.winner(q)] for a, q in zip(maps, z, strict=True)]
        answers[view] = chosen
        if view in ("shuffled", "reversed"):
            records[view] = rounded
    delta = {
        role: {
            k: resolutions(
                records["shuffled"][role][k],
                records["reversed"][role][k],
                answers["shuffled"][role][k],
                answers["reversed"][role][k],
            )
            for k in TEAMS
        }
        for role in p.ROLES
    }
    return answers, dict(raw=reverse_scores(values), decisions=delta)


def receipt(job, groups, raw, checks, archive):
    panels, model = fitted(job["fit"])
    if (
        job["protocol"] != study.PIN
        or job["source"] != digest(Path(__file__))
        or job["weights"] != expected(model)
        or job["tokens"] != model["plan"]["prompts"]
        or panels != groups
        or not d.fingerprint(archive)
    ):
        raise ValueError("Different training or recorded test groups")
    values = paired.verify(job, groups, PLAYERS, raw, checks)
    choices, reversal = decide(values)
    return dict(
        version=VERSION,
        job=job,
        checks=checks,
        choices=choices,
        reversal=reversal,
        raw=archive,
        readouts=READOUTS,
        questions=N,
        plan=model["plan"]["questions"],
    )


def locked(pin):
    doc = d.read(REPORT, pin)
    raw = d.read(RAW, doc["raw"], LIMIT, packed=True)
    job = doc["job"]
    expected_doc = receipt(job, fitted(job["fit"])[0], raw, doc["checks"], doc["raw"])
    if d.encode(doc) != d.encode(expected_doc):
        raise ValueError("Different physical answer or readout record")
    return doc
