"""Rebuild the paired reward experiment's eight design policies from frozen logits."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, localcontext
from pathlib import Path

from . import brake_choices as decoder
from . import paired_queries as paired
from . import reward_audit as fit
from .fetch import digest

r, p, d = fit.r, fit.p, paired.d
MODEL = (*r.LAYERS, "supervised", "league")
PLAYERS = ("base", *(f"designer-{variant}-{seed}" for seed in p.SEEDS for variant in MODEL))
TOKEN = Path("reports/reward-tokens.json")
REPORT = Path("reports/reward-choices.json")
RAW = d.archive(REPORT)
VERSION = "reward-choices-1"


def members(parent, trained):
    return {
        f"designer-{variant}-{seed}": source["run"]["seeds"][str(seed)][variant]["adapters"][
            "designer"
        ]
        for seed in p.SEEDS
        for variant in MODEL
        for source in [trained if variant in r.LAYERS else parent]
    }


def recorded(pin):
    model = d.read(fit.FIT, pin)
    job = model["plan"]
    spec = r.settings()
    if (
        model["version"] != fit.VERSION
        or job["protocol"] != r.PIN
        or job["previous"] != spec["sources"][str(p.FIT)]
        or digest(r.RESULT) != job["fields"]
        or job["settings"] != spec["fit"]
        or model["steps"] != fit.UPDATES * len(p.SEEDS) * len(r.LAYERS)
        or model["examples"] != fit.TRACES
        or model["adapters"] != 24
        or not 0 <= model["error"] <= 2e-10
        or not 0 <= model["gradient_error"] <= 2e-9
    ):
        raise ValueError("Missing, damaged or different paired game fit")
    return model


def decisions(values):
    """Average before rounding, retaining the original tie rule and logit correction."""
    if set(values) != set(PLAYERS) or any(a.shape != (r.M, 32) for a in values.values()):
        raise ValueError("Incomplete raw score set")
    policies = {v: [] for v in MODEL}
    agreements = {v: 0 for v in MODEL}
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = ROUND_HALF_EVEN
        for i, base in enumerate(values["base"]):
            for key in MODEL:
                group = [
                    decoder.probabilities(values[f"designer-{key}-{seed}"][i], base)
                    for seed in p.SEEDS
                ]
                combined = [sum(vals) / len(group) for vals in zip(*group, strict=True)]
                policies[key].append(decoder.rounded(combined))
                if len({decoder.winner(decoder.rounded(v)) for v in group}) == 1:
                    agreements[key] += 1
    return policies, agreements


def measurement(drafts, choices):
    d.names(drafts, "test")
    if set(choices) != set(r.METHODS) or any(len(v) != r.M for v in choices.values()):
        raise ValueError("Require an answer from each designer on all drawings")
    words = [d.REFERENCE]
    distinct = []
    for i, q in enumerate(drafts):
        wheels = [d.complete(q, choices[k][i]) for k in r.METHODS]
        group = list(dict.fromkeys(wheels))
        words.extend(group)
        distinct.append(len(group))
    if len(set(words)) != len(words):
        raise ValueError("Duplicated test wheel across questions")
    return dict(
        words=words,
        unique=len(words) - 1,
        launches=len(words) * 1280,
        multiplicity={str(i): distinct.count(i) for i in range(1, len(r.METHODS) + 1)},
    )


def receipt(job, groups, raw, checks, pin):
    cfg = r.settings()
    drafts = r.fresh(job["questions"])
    model = recorded(job["fit"])
    ticket = d.read(TOKEN, job["tokens"])
    task = cfg["sources"][str(p.TASKS)]
    board, _, parent, _ = decoder.experiment(task, cfg["sources"][str(p.FIT)])
    if (
        job["protocol"] != r.PIN
        or job["source"] != digest(Path(__file__))
        or job["weights"] != members(parent, model)
        or ticket["protocol"] != r.PIN
        or ticket["questions"] != job["questions"]
        or ticket["groups"] != groups
        or ticket["prompts"] != d.stamp(drafts)
        or ticket["tokens"] != r.M * p.USED
        or len(groups) != 2
        or not d.fingerprint(pin)
    ):
        raise ValueError("Different questions or identities")
    for j, sl in enumerate(p.sections("test")):
        group = groups[j]
        if (
            group["part"] != j
            or group["drafts"] != d.stamp(drafts[sl])
            or group["tokens"]["rows"] != 240
        ):
            raise ValueError("Different prompt group")
    values = paired.verify(job, groups, PLAYERS, raw, checks)
    policies, agreements = decisions(values)
    actions = {k: [d.ACTIONS[decoder.winner(row)] for row in v] for k, v in policies.items()}
    references = r.tasks.controls(drafts, board["model"])
    for key in ("zero", "local"):
        actions[key] = references[key]
    jobs = measurement(drafts, actions)
    same = {
        k: sum(a == b for a, b in zip(actions["fine_league"], v, strict=True))
        for k, v in actions.items()
    }
    return dict(
        version=VERSION,
        job=job,
        checks=checks,
        raw=pin,
        readouts=len(PLAYERS) * 32 * r.M,
        policies=policies,
        scale=p.SCALE,
        agreements=agreements,
        choices=actions,
        identical=same,
        measurement=jobs,
    )


def locked(pin):
    doc = d.read(REPORT, pin)
    raw = d.read(RAW, doc["raw"], paired.LIMIT, packed=True)
    groups = d.read(TOKEN, doc["job"]["tokens"])["groups"]
    expected = receipt(doc["job"], groups, raw, doc["checks"], doc["raw"])
    if d.encode(expected) != d.encode(doc):
        raise ValueError("Changed design decisions")
    return doc
