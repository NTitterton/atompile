"""Separate answer identity from a fixed marker position on the Two Cuts panel."""

from __future__ import annotations

import json
from pathlib import Path

from . import brake_choices as prior
from . import paired_queries as query
from .fetch import digest

p, d = prior.p, prior.d
VERSION = "marker-order-1"
CFG = Path("configs/marker-order.json")
PIN = "31faddb2c3c21c6ddfe2549309054cca28848c59826c81a9fbffd6506d331706"
TOKENS = Path("reports/marker-inputs.json")
REPORT = Path("reports/marker-choices.json")
RAW = d.archive(REPORT)
ORDERS = ("original", "cuts", "openings", "both")
TEAMS = ("base", *p.STAGES)
N = p.TEST
SIZE = 240
BLOCKS = 8
PLAYERS = p.names()
READOUTS = N * len(ORDERS) * query.WIDTH * len(PLAYERS)


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed presentation test")
    cfg = json.loads(CFG.read_text())
    if (
        cfg["version"] != VERSION
        or cfg["split"] != "test"
        or cfg["rows"] != N
        or cfg["group"] != SIZE
        or tuple(cfg["seeds"]) != p.SEEDS
        or tuple(cfg["roles"]) != p.ROLES
        or tuple(cfg["policies"]) != TEAMS
        or tuple(cfg["presentations"]) != ORDERS
        or any(Path(f).is_symlink() or digest(Path(f)) != h for f, h in cfg["sources"].items())
    ):
        raise ValueError("Changed original game, models, roles or ordering")
    return cfg


def moved(presentation, role):
    if presentation not in ORDERS or role not in p.ROLES:
        raise ValueError("Unknown player or presentation")
    return (
        presentation == "both" or presentation == dict(designer="cuts", inspector="openings")[role]
    )


def physical(index, presentation, role):
    if type(index) is not int or not 0 <= index < 16:
        raise ValueError("Expected a marker in 0..15")
    return 15 - index if moved(presentation, role) else index


def render(draft, encoding, presentation):
    question, markers = p.question(draft, encoding)
    if len(markers) != 16 or any(s.count("@") != 1 for s in markers):
        raise ValueError("Each option needs a cut and an opening")
    halves = [x.split("@") for x in markers]
    lines = [
        halves[physical(j, presentation, "designer")][0]
        + "@"
        + halves[physical(j, presentation, "inspector")][1]
        for j in range(16)
    ]
    return question, lines


def decide(values):
    """A single position can represent different physical choices for the two roles."""
    if set(values) != set(PLAYERS) or any(
        v.shape != (N * len(ORDERS), query.WIDTH) for v in values.values()
    ):
        raise ValueError("Expected four scores per player and drawing")
    choices = {}
    totals = {role: {k: [[0] * 16 for _ in range(N)] for k in TEAMS} for role in p.ROLES}
    for offset, name in enumerate(ORDERS):
        raw = prior.forecasts({k: z[N * offset : N * (offset + 1)] for k, z in values.items()})
        choices[name] = {}
        for role in p.ROLES:
            record = {}
            for team in TEAMS:
                policies = raw["designer" if team == "base" else role][team]
                record[team] = [physical(prior.winner(z), name, role) for z in policies]
                combined = totals[role][team]
                for i, row in enumerate(policies):
                    for j, v in enumerate(row):
                        combined[i][physical(j, name, role)] += v
            choices[name][role] = record
    choices["average"] = {
        role: {k: [row.index(max(row)) for row in panel] for k, panel in teams.items()}
        for role, teams in totals.items()
    }
    return choices


def original(choices, raw, checks):
    cfg = settings()["sources"]
    old = d.read(p.PRED, cfg[str(p.PRED)], p.LIMIT)
    earlier = d.read(p.RAW, cfg[str(p.RAW)], prior.LIMIT, packed=True)
    for i in range(2):
        previous = earlier[prior.key("test", i)]
        first = next(k for k in old["runs"][0] if k["part"] == i and k["case"] == "test")
        if (
            previous != raw[str(i)]
            or checks["forward"][str(i)]["prefix"]["sha256"] != first["prefix"]["sha256"]
        ):
            raise ValueError("Original scores or prefix changed")
    panel = choices["original"]
    for key in TEAMS:
        if [d.ACTIONS[j] for j in panel["designer"][key]] != old["votes"]["test"][key]:
            raise ValueError("Original designer choices changed")
        if key != "base" and panel["inspector"][key] != old["challenges"]["test"][key]:
            raise ValueError("Original inspector choices changed")
    if panel["designer"]["base"] != panel["inspector"]["base"]:
        raise ValueError("Unmodified control was inconsistent")


def receipt(job, groups, raw, checks, archive):
    cfg = settings()["sources"]
    ticket = d.read(TOKENS, job["tokens"])
    prompts = d.read(p.TOKENS, cfg[str(p.TOKENS)])
    weights = d.read(p.FIT, cfg[str(p.FIT)])["run"]["seeds"]
    expected = {
        f"{role}-{phase}-{seed}": weights[str(seed)][phase]["adapters"][role]
        for role, phase, seed in prior.MODELS
    }
    if (
        not d.fingerprint(archive)
        or job["weights"] != expected
        or job["protocol"] != PIN
        or job["source"] != digest(Path(__file__))
        or ticket["protocol"] != PIN
        or ticket["groups"] != groups
        or len(groups) != BLOCKS
        or ticket["tokens"] != N * len(ORDERS) * p.USED
        or ticket["queries"] != N * len(ORDERS) * 16
    ):
        raise ValueError("Different models or questions")
    for i, group in enumerate(groups):
        prior_group = prompts["groups"]["test"][str(i % 2)]
        if (
            group["permutation"] != PIN
            or group["treatment"] != ORDERS[i // 2]
            or group["index"] != i
            or group["part"] != i % 2
            or group["drafts"] != prior_group["drafts"]
            or group["tokens"]["positions"] != prior_group["tokens"]["positions"]
            or group["tokens"]["rows"] != SIZE
            or group["tokenizer"] != prompts["tokenizer"]
            or (i < 2 and group["tokens"] != prior_group["tokens"])
        ):
            raise ValueError("Changed order or prompt boundaries")
    values = query.verify(job, groups, PLAYERS, raw, checks)
    choices = decide(values)
    original(choices, raw, checks)
    return dict(
        version=VERSION,
        job=job,
        checks=checks,
        choices=choices,
        raw=archive,
        readouts=READOUTS,
        original=READOUTS // 4,
        questions=N,
    )


def locked(pin):
    doc = d.read(REPORT, pin)
    raw = d.read(RAW, doc["raw"], query.LIMIT, packed=True)
    groups = d.read(TOKENS, doc["job"]["tokens"])["groups"]
    if d.encode(doc) != d.encode(receipt(doc["job"], groups, raw, doc["checks"], doc["raw"])):
        raise ValueError("Different cut or opening decisions")
    return doc
