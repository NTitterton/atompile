"""Average three designer policies for each presentation before seeing test launches."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, localcontext
from pathlib import Path

from . import brake_choices as decoder
from . import outer_pairs as o
from . import paired_queries as paired
from .fetch import digest

p, d = o.p, o.d
PLAYERS = ("base", *(f"designer-{phase}-{seed}" for seed in p.SEEDS for phase in p.STAGES))
REPORT = Path("reports/outer-choices.json")
RAW = d.archive(REPORT)


def members(result):
    return {
        f"designer-{phase}-{seed}": result["run"]["seeds"][str(seed)][phase]["adapters"]["designer"]
        for seed in p.SEEDS
        for phase in p.STAGES
    }


def models(pin):
    data = d.read(o.FIT, pin)
    spec = o.settings()
    if (
        data["version"] != o.VERSION
        or data["protocol"] != o.PIN
        or (data["adapters"], data["steps"], data["rows"]) != (36, 10080, 161280)
        or set(data["views"]) != set(o.VIEWS)
        or not data["condition"]["proceed"]
        or data["condition"] != o.gate(data["condition"]["fine"])
    ):
        raise ValueError("Need two complete and eligible training runs")
    first, second = [data["views"][view]["plan"] for view in o.VIEWS]
    if first | dict(view="visible") != second:
        raise ValueError("Different training schedules")
    pins = set()
    for view, item in data["views"].items():
        plan = item["plan"]
        if (
            item["version"] != o.VERSION
            or plan["protocol"] != o.PIN
            or plan["view"] != view
            or plan["prompts"] != data["prompts"]
            or plan["questions"] != data["questions"]
            or plan["condition"] != data["condition"]
            or plan["revision"] != p.REVISION
            or plan["inputs"] != spec["sources"][str(p.TASKS)]
            or plan["training"] != spec["sources"][str(d.FIT)]
            or plan["parameters_per_player"] != spec["fit"]["parameters"]
            or plan["optimizer"] != p.hyperparameters(p.settings())
            or (item["steps"], item["rows"], item["adapters"]) != (5040, 80640, 18)
            or not 0 <= item["error"] <= 2e-10
            or not 0 <= item["gradient_error"] <= 2e-9
        ):
            raise ValueError("Unexpected training receipt")
        pins.update(members(item).values())
    if len(pins) != 18 or not all(map(d.fingerprint, pins)):
        raise ValueError("Missing or reused designer")
    return data


def decisions(values):
    """Average before rounding, retaining the original tie rule and logit correction."""
    if set(values) != set(PLAYERS) or any(a.shape != (p.TEST, 32) for a in values.values()):
        raise ValueError("Incomplete raw score set")
    policies = {v: [] for v in p.STAGES}
    agreements = {v: 0 for v in p.STAGES}
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = ROUND_HALF_EVEN
        for i, base in enumerate(values["base"]):
            for key in p.STAGES:
                group = [
                    decoder.probabilities(values[f"designer-{key}-{seed}"][i], base)
                    for seed in p.SEEDS
                ]
                combined = [sum(vals) / len(group) for vals in zip(*group, strict=True)]
                policies[key].append(decoder.rounded(combined))
                if len({decoder.winner(decoder.rounded(v)) for v in group}) == 1:
                    agreements[key] += 1
    return policies, agreements


def inputs(ticket, view, drafts):
    if view not in o.VIEWS or ticket["protocol"] != o.PIN or ticket["version"] != o.VERSION:
        raise ValueError("Unexpected input set")
    source = ticket["groups"][view]["test"]
    if set(source) != {"0", "1"}:
        raise ValueError("Missing test group")
    out = []
    for i, sl in enumerate(p.sections("test")):
        group = source[str(i)]
        if (
            group["part"] != i
            or group["mode"] != "test"
            or group["view"] != view
            or group["protocol"] != o.PIN
            or group["drafts"] != d.stamp(drafts[sl])
            or group["tokens"]["rows"] != p.PARTS["test"][i]
        ):
            raise ValueError("Mismatched test group")
        out.append(group)
    return out


def receipt(jobs, raw, checks, pin):
    if any(set(x) != set(o.VIEWS) for x in (jobs, raw, checks)) or not d.fingerprint(pin):
        raise ValueError("Two verified sets of answers required")
    fit = jobs["masked"]["fit"]
    result = models(fit)
    questions = result["questions"]
    drafts = o.reward.fresh(questions)
    ticket = d.read(o.TOKENS, result["prompts"])
    answers = {}
    probabilities = {}
    unanimous = {}
    for view in o.VIEWS:
        job = jobs[view]
        if (
            job["fit"] != fit
            or job["questions"] != questions
            or ticket["questions"] != questions
            or job["tokens"] != result["prompts"]
            or job["view"] != view
            or job["protocol"] != o.PIN
            or job["source"] != digest(Path(__file__))
            or job["weights"] != members(result["views"][view])
        ):
            raise ValueError("Incompatible trained designers, inputs or view")
        groups = inputs(ticket, view, drafts)
        values = paired.verify(job, groups, PLAYERS, raw[view], checks[view])
        scores, agreement = decisions(values)
        for variant, rows in scores.items():
            key = f"{view}_{variant}"
            answers[key] = [d.ACTIONS[decoder.winner(row)] for row in rows]
            probabilities[key] = rows
            unanimous[key] = agreement[variant]
    same = {
        stage: sum(a == b for a, b in zip(*(answers[f"{v}_{stage}"] for v in o.VIEWS), strict=True))
        for stage in p.STAGES
    }
    return dict(
        version=o.VERSION,
        protocol=o.PIN,
        questions=questions,
        tokens=result["prompts"],
        fit=fit,
        raw=pin,
        jobs=jobs,
        checks=checks,
        readouts=2 * len(PLAYERS) * 32 * p.TEST,
        scale=p.SCALE,
        policies=probabilities,
        choices=answers,
        unanimous=unanimous,
        identical=same,
    )


def locked(pin):
    data = d.read(REPORT, pin)
    raw = d.read(RAW, data["raw"], paired.LIMIT, packed=True)
    result = receipt(data["jobs"], raw, data["checks"], data["raw"])
    if d.encode(result) != d.encode(data):
        raise ValueError("Different scores or answers")
    return result
